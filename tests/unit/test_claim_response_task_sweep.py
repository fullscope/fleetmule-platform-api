"""The claim deadline sweep gives every open claim with a deadline its task.

A claim's deadline is a task, not an alert (ENG-625), and the overdue task list
shows it from there. The pass runs for every carrier, whatever its autopilot
switches, and only ever creates: completing, deleting or rescheduling the task
is a person's decision the sweep does not revisit.
"""

from datetime import UTC, date, datetime, timedelta
from itertools import count

import pytest
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.incident import (
    Incident,
    IncidentClaim,
    IncidentStatus,
)
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskStatus
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.autopilot.claim_sla import sweep_claim_deadlines
from src.settings.settings import get_settings

pytestmark = pytest.mark.asyncio

_n = count(1)


@pytest.fixture(autouse=True)
def _nobody_in_the_pilot(monkeypatch):
    """No carrier here is in the autopilot pilot: the task pass must not care."""
    monkeypatch.setattr(get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", set())
    monkeypatch.setattr(get_settings(), "AUTOPILOT_LIVE_CARRIERS", set())


async def _claim(
    db: AsyncSession,
    *,
    deadline_in: timedelta = timedelta(days=10),
    stage: str | None = None,
    incident_status: IncidentStatus = IncidentStatus.open,
) -> tuple[Client, Incident, IncidentClaim]:
    n = next(_n)
    carrier = Client(name=f"Claims Co {n}", usdot_number=f"777{n:04d}")
    await carrier.save(db)
    incident = Incident(
        client_id=carrier.id,
        incident_number=f"INC-2026-9{n:04d}",
        incident_datetime=datetime.now(UTC) - timedelta(days=20),
        status=incident_status,
    )
    await incident.save(db)
    fields = {"stage": stage} if stage else {}
    claim = IncidentClaim(
        incident_id=incident.id,
        claim_number=f"CLM-{n}",
        response_deadline=datetime.now(UTC) + deadline_in,
        **fields,
    )
    await claim.save(db)
    return carrier, incident, claim


async def _tasks(db: AsyncSession, carrier: Client) -> list[Task]:
    rows = await db.exec(select(Task).where(Task.client_id == carrier.id))
    return list(rows.all())


class TestResponseTaskSweep:
    async def test_a_claim_without_a_task_gets_one_outside_the_pilot(
        self, db: AsyncSession
    ):
        carrier, incident, claim = await _claim(db, deadline_in=timedelta(days=10))

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 1
        # The escalation half is still the pilot's alone.
        assert result.examined == 0
        (task,) = await _tasks(db, carrier)
        assert task.ai_dedup_key == f"claim-response-{claim.id}"
        assert task.created_source == TaskCreatedSource.ai_agent
        assert task.status == TaskStatus.todo
        assert task.module == "claims"
        assert (task.linked_entity_type, task.linked_entity_id) == (
            "incident",
            incident.id,
        )
        assert task.title.startswith(f"Respond to claim {claim.claim_number} by ")
        deadline = claim.response_deadline.date()
        # Due before the deadline (the carrier's buffer), never in the past.
        assert date.today() <= task.due_date < deadline

    async def test_a_second_sweep_creates_nothing(self, db: AsyncSession):
        carrier, _, _ = await _claim(db)

        await sweep_claim_deadlines(db)
        again = await sweep_claim_deadlines(db)

        assert again.tasks_created == 0
        assert len(await _tasks(db, carrier)) == 1

    async def test_a_completed_task_is_not_raised_again(self, db: AsyncSession):
        carrier, _, _ = await _claim(db)
        await sweep_claim_deadlines(db)
        (task,) = await _tasks(db, carrier)
        task.status = TaskStatus.done
        db.add(task)
        await db.flush()

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 0
        assert len(await _tasks(db, carrier)) == 1

    async def test_a_deleted_task_is_not_raised_again(self, db: AsyncSession):
        carrier, _, claim = await _claim(db)
        await sweep_claim_deadlines(db)
        (task,) = await _tasks(db, carrier)
        # What the delete route records before the row goes.
        db.add(
            AuditLog(
                client_id=carrier.id,
                action="task.deleted",
                target_type="task",
                target_id=str(task.id),
                metadata_={"title": task.title, "ai_dedup_key": task.ai_dedup_key},
            )
        )
        await db.delete(task)
        await db.flush()

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 0
        assert await _tasks(db, carrier) == []

    async def test_another_carriers_deleted_key_does_not_suppress_this_one(
        self, db: AsyncSession
    ):
        carrier, _, claim = await _claim(db)
        other, _, _ = await _claim(db)
        db.add(
            AuditLog(
                client_id=other.id,
                action="task.deleted",
                target_type="task",
                target_id="1",
                metadata_={"ai_dedup_key": f"claim-response-{claim.id}"},
            )
        )
        await db.flush()

        await sweep_claim_deadlines(db)

        assert len(await _tasks(db, carrier)) == 1

    async def test_claims_that_have_their_task_do_not_use_up_the_cap(
        self, db: AsyncSession, monkeypatch
    ):
        monkeypatch.setattr("src.services.autopilot.claim_sla.MAX_CLAIMS_PER_SWEEP", 1)
        # The earlier deadline is the one a deadline-ordered cap reaches first.
        first, _, _ = await _claim(db, deadline_in=timedelta(days=2))
        await sweep_claim_deadlines(db)
        second, _, _ = await _claim(db, deadline_in=timedelta(days=9))

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 1
        assert len(await _tasks(db, second)) == 1

    async def test_claims_whose_task_was_deleted_do_not_use_up_the_cap(
        self, db: AsyncSession, monkeypatch
    ):
        monkeypatch.setattr("src.services.autopilot.claim_sla.MAX_CLAIMS_PER_SWEEP", 1)
        first, _, _ = await _claim(db, deadline_in=timedelta(days=2))
        await sweep_claim_deadlines(db)
        (task,) = await _tasks(db, first)
        db.add(
            AuditLog(
                client_id=first.id,
                action="task.deleted",
                target_type="task",
                target_id=str(task.id),
                metadata_={"title": task.title, "ai_dedup_key": task.ai_dedup_key},
            )
        )
        await db.delete(task)
        await db.flush()
        second, _, _ = await _claim(db, deadline_in=timedelta(days=9))

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 1
        assert await _tasks(db, first) == []
        assert len(await _tasks(db, second)) == 1

    async def test_a_rescheduled_task_keeps_its_date(self, db: AsyncSession):
        carrier, _, _ = await _claim(db)
        await sweep_claim_deadlines(db)
        (task,) = await _tasks(db, carrier)
        task.due_date = date.today() + timedelta(days=1)
        db.add(task)
        await db.flush()

        await sweep_claim_deadlines(db)

        (after,) = await _tasks(db, carrier)
        assert after.due_date == date.today() + timedelta(days=1)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"stage": "closed"},
            {"incident_status": IncidentStatus.resolved},
            {"deadline_in": timedelta(days=-8)},
        ],
        ids=["closed-stage", "resolved-incident", "long-overdue"],
    )
    async def test_finished_or_long_past_claims_get_no_task(
        self, db: AsyncSession, kwargs
    ):
        carrier, _, _ = await _claim(db, **kwargs)

        result = await sweep_claim_deadlines(db)

        assert result.tasks_created == 0
        assert await _tasks(db, carrier) == []

    async def test_a_recently_overdue_claim_gets_a_task_due_today(
        self, db: AsyncSession
    ):
        carrier, _, _ = await _claim(db, deadline_in=timedelta(days=-2))

        await sweep_claim_deadlines(db)

        (task,) = await _tasks(db, carrier)
        assert task.due_date == date.today()
