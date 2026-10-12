"""What Molly did, over the API: the activity feed.

What counts as one feed item and where it stands is fleetmule-core's, and its
own suite covers that. This file covers what the API adds on top: the
decisions, undo and feedback each reader is offered, the permission gate, the
filters it validates, and the tag. How the activity log marks her entries is
tested with the activity log.

Skipped until the pinned ``fleetmule-core`` carries the feed: importing the
missing module at file scope would be a collection error, which aborts the
whole run rather than this file.
"""

import pytest

pytest.importorskip(
    "fleetmule_core.services.agent_activity_service",
    reason="fleetmule-core pin predates the agent activity feed",
)

from collections import Counter  # noqa: E402
from datetime import UTC, datetime, timedelta  # noqa: E402

from fastapi.routing import APIRoute  # noqa: E402
from fleetmule_core.models.agent_action import (  # noqa: E402
    AgentAction,
    AgentActionFeedback,
    AgentActionStatus,
    AgentActionType,
    AgentRiskTier,
    AgentSourceKind,
    DecisionMode,
)
from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.carrier_role import CarrierRole  # noqa: E402
from fleetmule_core.models.task import Task, TaskCreatedSource  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.models.user_carrier_role import UserCarrierRole  # noqa: E402
from fleetmule_core.services.agent_activity_service import (  # noqa: E402
    ActivityState,
)
from httpx import AsyncClient  # noqa: E402
from sqlalchemy import event  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from src.core.security import create_access_token  # noqa: E402

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _url(carrier: Client, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier.id}/agent-activity{suffix}"


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="Activity Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _member(
    db: AsyncSession, carrier: Client, role_name: str, email: str
) -> User:
    """A user holding the seeded *role_name* on *carrier*, and nothing else."""
    user = User(email=email, first_name=role_name, last_name="Member", is_active=True)
    await user.save(db)
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)
    return user


async def _action(
    db: AsyncSession, carrier: Client, status: AgentActionStatus, **columns
) -> AgentAction:
    row = AgentAction(
        client_id=carrier.id,
        action_type=AgentActionType.create_task,
        risk_tier=AgentRiskTier.a,
        status=status,
        mode=columns.pop("mode", DecisionMode.queued),
        source_kind=AgentSourceKind.cron_agent,
        decision_reason="capability_requires_approval",
        summary=columns.pop("summary", "Create a task to chase the MVR"),
        permission_key="tasks.create",
        **columns,
    )
    await row.save(db)
    return row


async def _ai_task(db: AsyncSession, carrier: Client, **columns) -> Task:
    task = Task(
        client_id=carrier.id,
        title=columns.pop("title", "Collect the missing MVR"),
        created_source=TaskCreatedSource.ai_agent,
        **columns,
    )
    await task.save(db)
    return task


def _by_key(response) -> dict[tuple[str, int], dict]:
    assert response.status_code == 200, response.text
    return {(item["kind"], item["id"]): item for item in response.json()["items"]}


# ──────────────────────────────────────────────
# What each item offers
# ──────────────────────────────────────────────


class TestWhatEachItemOffers:
    @pytest.mark.asyncio
    async def test_each_item_says_what_its_reader_may_do_about_it(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "AV100001")
        owner = await _member(db, carrier, "carrier_owner", "owner-av1@av.test")
        now = datetime.now(UTC)
        made = Task(client_id=carrier.id, title="Chase the MVR", created_by=owner.id)
        await made.save(db)
        done = await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            executed_at=now - timedelta(minutes=5),
            result={"status_code": 201, "resource_id": made.id},
            entity_type="driver",
            entity_id=12,
            feedback=AgentActionFeedback.up,
        )
        waiting = await _action(
            db, carrier, AgentActionStatus.proposed, expires_at=now + timedelta(days=1)
        )
        noticed = await _ai_task(db, carrier)

        items = _by_key(await client.get(_url(carrier), headers=_auth(owner)))

        expected = {
            ("agent_action", done.id): {
                "state": "done",
                "status": "executed",
                "action_id": done.id,
                "can_undo": True,
                "can_decide": False,
                "can_give_feedback": True,
                "feedback": "up",
                "entity": {"type": "driver", "id": 12},
            },
            ("agent_action", waiting.id): {
                "state": "waiting",
                "can_undo": False,
                "can_decide": True,
            },
            ("task", noticed.id): {
                "state": "done",
                "action_id": None,
                "can_undo": None,
                "can_decide": None,
                "can_give_feedback": None,
                "feedback": None,
                "entity": None,
            },
        }
        for key, fields in expected.items():
            assert {name: items[key][name] for name in fields} == fields, key
        # A task a person made is not Molly's, even when she asked for it.
        assert ("task", made.id) not in items

    @pytest.mark.asyncio
    async def test_a_page_costs_the_same_queries_whatever_its_length(
        self, client: AsyncClient, db: AsyncSession, engine
    ):
        """Each action on the page asks what its reader may do about it, and
        after the first the answers come from the request's permission cache, so
        items add no round trips."""
        carrier = await _carrier(db, "AV100020")
        owner = await _member(db, carrier, "carrier_owner", "owner-av20@av.test")
        now = datetime.now(UTC)

        async def add_a_proposal_and_a_done_action() -> None:
            await _action(
                db, carrier, AgentActionStatus.proposed, expires_at=now + timedelta(1)
            )
            await _action(
                db,
                carrier,
                AgentActionStatus.executed,
                mode=DecisionMode.auto,
                executed_at=now,
            )

        async def listed() -> tuple[int, int]:
            statements: list[str] = []

            def record(conn, cursor, statement, *args) -> None:
                statements.append(statement)

            event.listen(engine.sync_engine, "before_cursor_execute", record)
            try:
                response = await client.get(_url(carrier), headers=_auth(owner))
            finally:
                event.remove(engine.sync_engine, "before_cursor_execute", record)
            return len(response.json()["items"]), len(statements)

        await add_a_proposal_and_a_done_action()
        await listed()
        two = await listed()
        for _ in range(2):
            await add_a_proposal_and_a_done_action()
        six = await listed()

        assert (two[0], six[0]) == (2, 6)
        assert six[1] == two[1]

    @pytest.mark.asyncio
    async def test_a_proposal_past_its_deadline_offers_no_decision(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The row still says ``proposed`` until the sweep reaches it.

        The owner may decide a live proposal, so the only thing standing
        between this one and an Approve button that answers 410 is
        ``action_affordances`` checking the deadline itself.
        """
        carrier = await _carrier(db, "AV100002")
        owner = await _member(db, carrier, "carrier_owner", "owner-av2@av.test")
        lapsed = await _action(
            db,
            carrier,
            AgentActionStatus.proposed,
            expires_at=datetime.now(UTC) - timedelta(minutes=1),
        )

        item = _by_key(await client.get(_url(carrier), headers=_auth(owner)))[
            ("agent_action", lapsed.id)
        ]

        assert (item["state"], item["status"], item["can_decide"]) == (
            "stopped",
            "expired",
            False,
        )

    @pytest.mark.asyncio
    async def test_a_viewer_is_offered_nothing_about_an_action(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "AV100003")
        viewer = await _member(db, carrier, "viewer", "viewer-av3@av.test")
        now = datetime.now(UTC)
        made = Task(client_id=carrier.id, title="Chase the MVR")
        await made.save(db)
        done = await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            executed_at=now,
            result={"status_code": 201, "resource_id": made.id},
        )
        waiting = await _action(
            db, carrier, AgentActionStatus.proposed, expires_at=now + timedelta(days=1)
        )

        items = _by_key(await client.get(_url(carrier), headers=_auth(viewer)))

        for key in (("agent_action", done.id), ("agent_action", waiting.id)):
            assert (
                items[key]["can_undo"],
                items[key]["can_decide"],
                items[key]["can_give_feedback"],
            ) == (False, False, False)


# ──────────────────────────────────────────────
# Who may read it
# ──────────────────────────────────────────────


class TestWhoMayRead:
    @pytest.mark.parametrize("suffix", ["", "/summary"])
    @pytest.mark.asyncio
    async def test_a_viewer_may_read_and_a_role_without_agent_view_may_not(
        self, client: AsyncClient, db: AsyncSession, suffix: str
    ):
        """``billing_manager`` holds no ``agent.view``: a member, and refused."""
        carrier = await _carrier(db, "AV200001")
        viewer = await _member(db, carrier, "viewer", "viewer-av20@av.test")
        billing = await _member(db, carrier, "billing_manager", "billing-av20@av.test")
        params = {"since": datetime.now(UTC).isoformat()} if suffix else None

        allowed = await client.get(
            _url(carrier, suffix), headers=_auth(viewer), params=params
        )
        refused = await client.get(
            _url(carrier, suffix), headers=_auth(billing), params=params
        )

        assert allowed.status_code == 200, allowed.text
        assert refused.status_code == 403

    @pytest.mark.asyncio
    async def test_nobody_sees_a_task_or_run_their_own_routes_hide(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A recruiter holds ``agent.view`` but neither ``tasks.delete`` nor
        ``automations.view``: of Molly's tasks they see the one assigned to
        them, and no run — in the feed and in its count. The owner sees all."""
        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, "AV200002")
        owner = await _member(db, carrier, "carrier_owner", "owner-av22@av.test")
        recruiter = await _member(db, carrier, "recruiter", "recruiter-av22@av.test")
        theirs = await _ai_task(
            db, carrier, title="Call the new hire", assignee_ids=[recruiter.id]
        )
        not_theirs = await _ai_task(db, carrier, title="Terminate J. Smith")
        automation = ScheduledTask(
            client_id=carrier.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await automation.save(db)
        now = datetime.now(UTC)
        run = ScheduledTaskRun(
            scheduled_task_id=automation.id,
            client_id=carrier.id,
            status=RunStatus.success,
            started_at=now - timedelta(minutes=5),
            finished_at=now,
        )
        await run.save(db)
        since = (now - timedelta(days=1)).isoformat()

        async def seen(user: User) -> tuple[set, int, list[str]]:
            page = await client.get(_url(carrier), headers=_auth(user))
            summary = await client.get(
                _url(carrier, "/summary"), headers=_auth(user), params={"since": since}
            )
            assert summary.status_code == 200, summary.text
            body = summary.json()
            hidden = page.json()["hidden"]
            assert body.pop("hidden") == hidden
            counted = sum(count for key, count in body.items() if key != "since")
            return set(_by_key(page)), counted, hidden

        # And each is told what was left out, so an empty answer is not "nothing".
        assert await seen(recruiter) == (
            {("task", theirs.id)},
            1,
            ["others_tasks", "automation_runs"],
        )
        assert await seen(owner) == (
            {
                ("task", theirs.id),
                ("task", not_theirs.id),
                ("automation_run", run.id),
            },
            3,
            [],
        )

    @pytest.mark.asyncio
    async def test_a_role_holding_only_agent_view_sees_only_her_actions(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A carrier can make a role that holds ``agent.view`` and nothing else.
        Its members may not open a task, the triage log or an automation, so the
        feed shows them none of those — her actions only, listed and counted.
        The owner, beside them, sees all four."""
        from fleetmule_core.models.autopilot import (
            AutopilotActionEvent,
            AutopilotActionStatus,
            AutopilotActionType,
            AutopilotActor,
            MessageCategory,
        )
        from fleetmule_core.models.carrier_permission import CarrierPermission
        from fleetmule_core.models.carrier_role_permission import (
            CarrierRolePermission,
        )
        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, "AV200003")
        owner = await _member(db, carrier, "carrier_owner", "owner-av23@av.test")
        role = CarrierRole(name="Molly watcher", carrier_id=carrier.id)
        await role.save(db)
        agent_view = (
            await db.exec(
                select(CarrierPermission).where(CarrierPermission.key == "agent.view")
            )
        ).one()
        db.add(
            CarrierRolePermission(
                carrier_role_id=role.id, carrier_permission_id=agent_view.id
            )
        )
        await db.commit()
        watcher = User(
            email="watcher-av23@av.test",
            first_name="Molly",
            last_name="Watcher",
            is_active=True,
        )
        await watcher.save(db)
        await UserCarrierRole(
            user_id=watcher.id, carrier_id=carrier.id, carrier_role_id=role.id
        ).save(db)

        now = datetime.now(UTC)
        action = await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            mode=DecisionMode.auto,
            executed_at=now,
        )
        task = await _ai_task(db, carrier, assignee_ids=[watcher.id])
        triage = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="claims:new-claim-notice",
            category=MessageCategory.claims,
            action_type=AutopilotActionType.create_task,
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.executed,
        )
        await triage.save(db)
        automation = ScheduledTask(
            client_id=carrier.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await automation.save(db)
        run = ScheduledTaskRun(
            scheduled_task_id=automation.id,
            client_id=carrier.id,
            status=RunStatus.success,
            started_at=now - timedelta(minutes=5),
            finished_at=now,
        )
        await run.save(db)
        since = (now - timedelta(days=1)).isoformat()

        async def seen(user: User) -> tuple[set, int, list[str]]:
            page = await client.get(_url(carrier), headers=_auth(user))
            summary = await client.get(
                _url(carrier, "/summary"), headers=_auth(user), params={"since": since}
            )
            assert summary.status_code == 200, summary.text
            body = summary.json()
            hidden = page.json()["hidden"]
            assert body.pop("hidden") == hidden
            counted = sum(count for key, count in body.items() if key != "since")
            return set(_by_key(page)), counted, hidden

        assert await seen(watcher) == (
            {("agent_action", action.id)},
            1,
            ["tasks", "inbox_triage", "automation_runs"],
        )
        assert await seen(owner) == (
            {
                ("agent_action", action.id),
                ("task", task.id),
                ("autopilot_event", triage.id),
                ("automation_run", run.id),
            },
            4,
            [],
        )


# ──────────────────────────────────────────────
# Filters
# ──────────────────────────────────────────────


class TestFilters:
    @pytest.mark.asyncio
    async def test_a_candidate_page_asking_by_the_old_name_finds_the_driver(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A person is filed as ``driver`` whatever their status (ENG-947), and
        ``candidate`` is still accepted when asking."""
        carrier = await _carrier(db, "AV300001")
        owner = await _member(db, carrier, "carrier_owner", "owner-av31@av.test")
        about_them = await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            executed_at=datetime.now(UTC),
            entity_type="driver",
            entity_id=31,
        )
        task_about_them = await _ai_task(
            db, carrier, linked_entity_type="driver", linked_entity_id=31
        )
        await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            executed_at=datetime.now(UTC),
            entity_type="driver",
            entity_id=32,
        )

        items = _by_key(
            await client.get(
                _url(carrier),
                headers=_auth(owner),
                params={"entity_type": "candidate", "entity_id": 31},
            )
        )

        assert set(items) == {
            ("agent_action", about_them.id),
            ("task", task_about_them.id),
        }

    @pytest.mark.parametrize(
        "params",
        [{"entity_type": "driver"}, {"entity_id": 31}],
        ids=["type-only", "id-only"],
    )
    @pytest.mark.asyncio
    async def test_half_of_a_record_is_refused(
        self, client: AsyncClient, db: AsyncSession, params: dict
    ):
        carrier = await _carrier(db, "AV300002")
        owner = await _member(db, carrier, "carrier_owner", "owner-av32@av.test")

        response = await client.get(_url(carrier), headers=_auth(owner), params=params)

        assert response.status_code == 422


# ──────────────────────────────────────────────
# The summary
# ──────────────────────────────────────────────


class TestSummary:
    @pytest.mark.asyncio
    async def test_the_summary_counts_what_the_feed_lists(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "AV400001")
        owner = await _member(db, carrier, "carrier_owner", "owner-av4@av.test")
        now = datetime.now(UTC)
        await _action(
            db,
            carrier,
            AgentActionStatus.executed,
            created_at=now - timedelta(days=3),
            executed_at=now - timedelta(hours=2),
        )
        await _action(
            db, carrier, AgentActionStatus.proposed, expires_at=now + timedelta(days=2)
        )
        await _action(db, carrier, AgentActionStatus.failed, executed_at=now)
        # Outside the window, so it is in neither answer.
        await _action(
            db,
            carrier,
            AgentActionStatus.shadowed,
            created_at=now - timedelta(days=2),
        )
        await _ai_task(db, carrier)
        since = (now - timedelta(hours=24)).isoformat()

        summary = await client.get(
            _url(carrier, "/summary"), headers=_auth(owner), params={"since": since}
        )
        listed = await client.get(
            _url(carrier), headers=_auth(owner), params={"since": since, "limit": 100}
        )

        assert summary.status_code == 200, summary.text
        assert listed.json()["has_more"] is False
        states = Counter(item["state"] for item in listed.json()["items"])
        assert sum(states.values()) == 4
        body = summary.json()
        assert {state.value: body[state.value] for state in ActivityState} == {
            state.value: states.get(state.value, 0) for state in ActivityState
        }

    def test_the_summary_names_every_state(self):
        """A state added in core without a field here would fail every summary."""
        from src.schemas.agent_activity import AgentActivitySummary

        assert set(AgentActivitySummary.model_fields) - {"since", "hidden"} == {
            state.value for state in ActivityState
        }

    @pytest.mark.asyncio
    async def test_since_is_required_and_a_bare_one_is_read_as_utc(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "AV400002")
        owner = await _member(db, carrier, "carrier_owner", "owner-av42@av.test")
        await _ai_task(db, carrier)
        bare = (datetime.now(UTC) - timedelta(hours=1)).replace(tzinfo=None)

        missing = await client.get(_url(carrier, "/summary"), headers=_auth(owner))
        naive = await client.get(
            _url(carrier, "/summary"),
            headers=_auth(owner),
            params={"since": bare.isoformat()},
        )

        assert missing.status_code == 422
        assert naive.status_code == 200, naive.text
        assert naive.json()["done"] == 1
        assert datetime.fromisoformat(naive.json()["since"]) == bare.replace(tzinfo=UTC)


# ──────────────────────────────────────────────
# Reads only
# ──────────────────────────────────────────────


class TestReadsOnly:
    def test_every_route_is_a_read_the_agent_can_reach(self):
        """Nothing here may write: undo and decisions live on untagged routers."""
        from src.main import app

        routes = [
            route
            for route in app.routes
            if isinstance(route, APIRoute) and "/agent-activity" in route.path
        ]

        assert routes, "no agent-activity routes found; this proves nothing"
        for route in routes:
            assert route.methods == {"GET"}, route.operation_id
            assert any(str(tag).startswith("agent:") for tag in route.tags or [])
