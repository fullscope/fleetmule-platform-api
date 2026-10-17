"""P4R-11: every api task producer goes through create_or_touch + the resolver.

Per producer: one task per fact on redelivery, a non-empty assignee, an
``assignment_reason``, and exactly one ``task_assigned`` notification for the
assignee. Plus the grep guard that keeps direct ``Task(...)`` out of ``src``
(the human REST route is the one allowed exception).

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import ast
import itertools
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fleetmule_core.models.candidate_step_state import CandidateStepState  # noqa: F401
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskType
from fleetmule_core.models.task import Task, TaskPriority
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import driver_archive
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services import agent_work
from src.workers.tasks.event_handlers import EVENT_HANDLERS, HandlerContext

_seq = itertools.count(77_000_001)
SETTINGS = {"assistant": {"agent_tasks_enabled": True, "event_agents_enabled": True}}


async def _carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(
        name="Producers LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
        settings=SETTINGS,
    )
    await carrier.save(db)
    return carrier


async def _staff(db: AsyncSession, carrier: Carrier, admin: User, role: str) -> User:
    user = User(email=f"staff{next(_seq)}@example.com", first_name="Staff")
    await user.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=admin
    )
    return user


async def _driver(
    db: AsyncSession, carrier: Carrier, recruiter_id: int | None = None
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Dana",
        last_name="Candidate",
        email=f"dana{next(_seq)}@example.com",
        status=DriverStatus.lead,
        recruiter_user_id=recruiter_id,
    )
    await driver.save(db)
    await DriverApplication(
        driver_id=driver.id,
        ssn_encrypted="enc:x",
        fcra_consent=True,
        psp_consent=True,
        drug_alcohol_consent=True,
        clearinghouse_consent=True,
    ).save(db)
    return driver


async def _tasks(db: AsyncSession, carrier: Carrier) -> list[Task]:
    return list((await db.exec(select(Task).where(Task.client_id == carrier.id))).all())


async def _notices(db: AsyncSession, user: User) -> list[UserNotification]:
    rows = (
        await db.exec(
            select(UserNotification).where(UserNotification.user_id == user.id)
        )
    ).all()
    return [r for r in rows if (r.dedup_key or "").startswith("task_assigned:")]


async def _ctx(db, carrier, **event_kw) -> HandlerContext:
    event = DomainEvent(client_id=carrier.id, source="readiness", **event_kw)
    db.add(event)
    await db.flush()
    trigger = ScheduledTask(
        client_id=carrier.id,
        name="T",
        task_type=ScheduledTaskType.event_agent,
        delivery_channels=[],
        next_run_at=None,
        config={},
        is_system=True,
    )
    await trigger.save(db)
    return HandlerContext(event=event, task=trigger, carrier=carrier)


async def _run_twice(handler: str, db, carrier, **event_kw) -> None:
    for _ in range(2):
        ctx = await _ctx(db, carrier, **event_kw)
        await EVENT_HANDLERS[handler](db, ctx)


def _assert_owned_once(tasks: list[Task], notices: list, *, reason: str) -> None:
    assert len(tasks) == 1
    assert tasks[0].assignee_ids
    assert tasks[0].assignment_reason == reason
    assert len(notices) == 1


class TestEventHandlers:
    async def test_blocked_step_goes_to_the_candidates_recruiter(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        recruiter = await _staff(db, carrier, admin_user, "recruiter")
        driver = await _driver(db, carrier, recruiter_id=recruiter.id)

        await _run_twice(
            "hiring_step_blocked_post",
            db,
            carrier,
            event_type="hiring_step_blocked",
            entity_type="driver",
            entity_id=driver.id,
            payload={"step_id": "mvr", "reason_code": "missing_license"},
        )

        tasks = await _tasks(db, carrier)
        _assert_owned_once(tasks, await _notices(db, recruiter), reason="explicit")
        assert tasks[0].assignee_ids == [recruiter.id]

    async def test_stall_without_a_recruiter_goes_to_the_hiring_role(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        hiring = await _staff(db, carrier, admin_user, "recruiter")
        driver = await _driver(db, carrier)

        await _run_twice(
            "candidate_stall_task",
            db,
            carrier,
            event_type="candidate_stalled",
            entity_type="driver",
            entity_id=driver.id,
            payload={"step_id": "mvr", "days_blocked": 5},
        )

        _assert_owned_once(
            await _tasks(db, carrier),
            await _notices(db, hiring),
            reason="domain_role:recruiter",
        )

    async def test_order_failed_is_assigned_and_notified_once(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        hiring = await _staff(db, carrier, admin_user, "recruiter")
        driver = await _driver(db, carrier)

        await _run_twice(
            "order_failed_task",
            db,
            carrier,
            event_type="screening_order_failed",
            entity_type="driver",
            entity_id=driver.id,
            payload={"screening_type": "mvr", "reason_code": "bad_license"},
        )

        _assert_owned_once(
            await _tasks(db, carrier),
            await _notices(db, hiring),
            reason="domain_role:recruiter",
        )

    async def test_document_renewal_goes_to_the_documents_owner(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        ops = await _staff(db, carrier, admin_user, "driver_ops")

        await _run_twice(
            "document_renewal_task",
            db,
            carrier,
            event_type="document_expiring",
            entity_type="document",
            entity_id=501,
            entity_name="Medical card",
        )

        _assert_owned_once(
            await _tasks(db, carrier),
            await _notices(db, ops),
            reason="domain_role:driver_ops",
        )


class TestAgentWorkProducers:
    async def test_blocked_sweep_assigns_notifies_once_and_dedups(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        recruiter = await _staff(db, carrier, admin_user, "recruiter")
        await _driver(db, carrier, recruiter_id=recruiter.id)

        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)
        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        tasks = await _tasks(db, carrier)
        assert tasks
        assert all(t.assignee_ids == [recruiter.id] for t in tasks)
        assert all(t.assignment_reason == "explicit" for t in tasks)
        # One bell per task created, none for the second sweep.
        assert len(await _notices(db, recruiter)) == len(tasks)

    async def test_flagged_screening_is_assigned_and_notified_once(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        hiring = await _staff(db, carrier, admin_user, "recruiter")
        driver = await _driver(db, carrier)

        for _ in range(2):
            await agent_work.create_flagged_screening_task(
                db,
                driver=driver,
                screening_type="mvr",
                document_id=31,
                summary="Three violations.",
            )

        _assert_owned_once(
            await _tasks(db, carrier),
            await _notices(db, hiring),
            reason="domain_role:recruiter",
        )

    def test_the_interim_resolver_is_gone(self):
        assert not hasattr(agent_work, "resolve_assignee_ids")


class TestPermitProducers:
    def _permit(self, carrier: Carrier, **kw) -> VehiclePermit:
        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=20,
            permit_type=PermitType.oregon,
            status=PermitStatus.failed,
            retry_count=kw.pop("retry_count", 0),
            renewal_due_at=kw.pop("renewal_due_at", None),
            **kw,
        )
        permit.id = 9
        return permit

    async def test_permit_failure_task(self, db: AsyncSession, admin_user: User):
        from src.services.permit_alert_service import create_permit_failure_task

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        fleet = await _staff(db, carrier, admin_user, "fleet_manager")
        permit = self._permit(carrier)

        for _ in range(2):
            await create_permit_failure_task(db, permit, "Portal timed out")

        _assert_owned_once(
            await _tasks(db, carrier),
            await _notices(db, fleet),
            reason="domain_role:fleet_manager",
        )

    async def test_permit_failure_next_retry_is_a_new_fact(
        self, db: AsyncSession, admin_user: User
    ):
        from src.services.permit_alert_service import create_permit_failure_task

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await create_permit_failure_task(db, self._permit(carrier), "e")
        await create_permit_failure_task(db, self._permit(carrier, retry_count=1), "e")

        assert len(await _tasks(db, carrier)) == 2

    async def test_permit_renewal_task(self, db: AsyncSession, admin_user: User):
        from src.services.permit_renewal_service import _create_renewal_alert_task

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        fleet = await _staff(db, carrier, admin_user, "fleet_manager")
        permit = self._permit(carrier, renewal_due_at=datetime(2026, 11, 1, tzinfo=UTC))

        for _ in range(2):
            await _create_renewal_alert_task(db, permit)

        tasks = await _tasks(db, carrier)
        _assert_owned_once(
            tasks, await _notices(db, fleet), reason="domain_role:fleet_manager"
        )
        assert tasks[0].ai_dedup_key == f"permit_renewal:{permit.id}:2026-11-01"

    async def test_irp_review_task(self, db: AsyncSession, admin_user: User):
        from src.workers.tasks.irp_extraction import _create_review_task

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        fleet = await _staff(db, carrier, admin_user, "fleet_manager")
        irp = SimpleNamespace(
            id=5,
            client_id=carrier.id,
            vehicle_id=20,
            extraction_confidence=0.4,
        )

        for _ in range(2):
            await _create_review_task(db, irp, None)

        tasks = await _tasks(db, carrier)
        _assert_owned_once(
            tasks, await _notices(db, fleet), reason="domain_role:fleet_manager"
        )
        assert tasks[0].ai_dedup_key == "irp_review:5"


class TestTerminationProducer:
    async def test_terminating_user_owns_it_and_is_told_once(
        self, db: AsyncSession, admin_user: User
    ):
        from src.services.termination_followup_service import (
            _create_task_if_not_exists,
        )

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        actor = await _staff(db, carrier, admin_user, "carrier_admin")

        for _ in range(2):
            await _create_task_if_not_exists(
                db,
                client_id=carrier.id,
                driver_id=42,
                actor_id=actor.id,
                dedup_key="driver:termination:ap_followup:driver:42",
                title="Notify AP",
                description="d",
                priority=TaskPriority.high,
            )

        tasks = await _tasks(db, carrier)
        _assert_owned_once(tasks, await _notices(db, actor), reason="explicit")
        assert tasks[0].assignee_ids == [actor.id]


class TestClaimAutopilotProducer:
    async def test_claim_task_is_owned_notified_once_and_keeps_its_origin(
        self, db: AsyncSession, admin_user: User
    ):
        from src.services.autopilot.claim_autopilot import _upsert_task

        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        claim = SimpleNamespace(id=3, incident_id=11)
        conversation = SimpleNamespace(id=7)
        message = SimpleNamespace(id=70)

        results = []
        for _ in range(2):
            results.append(
                await _upsert_task(
                    db,
                    carrier_id=carrier.id,
                    claim=claim,
                    conversation=conversation,
                    message=message,
                    dedup_key="claim:3:respond",
                    title="Respond to claim",
                    description="d",
                    due_date=date(2026, 11, 1),
                    priority=TaskPriority.high,
                )
            )

        assert [created for _, created in results] == [True, False]
        tasks = await _tasks(db, carrier)
        _assert_owned_once(
            tasks, await _notices(db, admin_user), reason="carrier_owner"
        )
        assert tasks[0].source_conversation_id == 7
        assert tasks[0].source_message_id == 70


def find_direct_task_constructions(tree: ast.AST) -> list[int]:
    """Line numbers of every way a module can build a ``Task`` row directly.

    Catches ``Task(...)``, a call through any alias of the model
    (``from ... import Task as T``; ``import ... as m`` then ``m.Task(...)``),
    and ``Task.model_validate`` / ``Task.model_construct``. A regex over text
    misses the aliases and flags comments and strings.
    """
    aliases = {"Task"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "Task":
                    aliases.add(a.asname or a.name)
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in aliases:
            hits.append(node.lineno)
        elif isinstance(fn, ast.Attribute):
            if fn.attr == "Task" and isinstance(fn.value, ast.Name | ast.Attribute):
                hits.append(node.lineno)
            elif (
                fn.attr in {"model_validate", "model_construct"}
                and isinstance(fn.value, ast.Name)
                and fn.value.id in aliases
            ):
                hits.append(node.lineno)
    return hits


class TestArchivedCandidateEventHandler:
    async def test_archived_candidate_task_routes_to_hiring(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        hiring = await _staff(db, carrier, admin_user, "recruiter")
        await _staff(db, carrier, admin_user, "driver_ops")
        driver = await _driver(db, carrier)
        await driver_archive.archive(db, driver=driver, actor=None)
        assert driver.status == DriverStatus.archived

        await _run_twice(
            "candidate_stall_task",
            db,
            carrier,
            event_type="candidate_stalled",
            entity_type="driver",
            entity_id=driver.id,
            payload={"step_id": "mvr", "days_blocked": 5},
        )

        tasks = await _tasks(db, carrier)
        assert len(tasks) == 1
        assert tasks[0].assignee_ids == [hiring.id]
        assert tasks[0].assignment_reason == "domain_role:recruiter"
        assert len(await _notices(db, hiring)) == 1


class TestNoDirectTaskConstruction:
    """Mirror of PAI-B1's guard: a ``Task`` row is built by the human route only."""

    #: The human REST create, which is a person's own action.
    ALLOWED = {"api/v1/endpoints/tasks.py"}

    def test_detector_catches_each_construction_form(self):
        code = chr(10).join(
            [
                "from m import Task as T",
                "import m",
                "Task(a=1)",
                "T(a=1)",
                "m.Task(a=1)",
                "Task.model_validate({})",
                "T.model_construct()",
                "# Task(a=1)",
                "x = 'Task(a=1)'",
            ]
        )
        assert find_direct_task_constructions(ast.parse(code)) == [3, 4, 5, 6, 7]

    def test_only_the_human_route_constructs_a_task(self):
        src = Path(__file__).resolve().parents[2] / "src"
        assert src.is_dir(), f"scan root missing: {src}"
        offenders = []
        scanned = 0
        for path in src.rglob("*.py"):
            rel = path.relative_to(src).as_posix()
            if rel in self.ALLOWED:
                continue
            scanned += 1
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            offenders += [f"{rel}:{n}" for n in find_direct_task_constructions(tree)]
        assert scanned > 0, "the guard scanned no files"
        assert offenders == [], (
            "Build tasks with agent_task_service.create_or_touch + "
            f"assignee_resolver, not Task(...): {offenders}"
        )
