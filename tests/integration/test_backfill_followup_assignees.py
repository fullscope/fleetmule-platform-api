"""P4R-06: the human-run backfill script assigns old unassigned follow-ups."""

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.task import Task, TaskCreatedSource
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


async def _setup(db: AsyncSession, owner: User, n: int = 3) -> Client:
    carrier = Client(
        name="Backfill Co", usdot_number="9900500", driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    for i in range(n):
        await Task(
            client_id=carrier.id,
            title=f"Final pay {i}",
            module="driver_ops",
            linked_entity_type="driver",
            linked_entity_id=i,
            created_source=TaskCreatedSource.ai_agent,
            ai_dedup_key=f"driver:termination:ap_followup:driver:{i}",
            assignee_ids=[],
        ).save(db)
    return carrier


class TestBackfillScript:
    async def test_dry_run_is_the_default_and_writes_nothing(
        self, db: AsyncSession, admin_user: User
    ):
        from scripts.backfill_followup_assignees import _parse_args, run

        assert _parse_args([]).execute is False
        carrier = await _setup(db, admin_user)

        result = await run(db, client_id=carrier.id, execute=False)

        assert result.assigned == 3
        tasks = (await db.exec(select(Task).where(Task.client_id == carrier.id))).all()
        assert all(t.assignee_ids == [] for t in tasks)
        assert (await db.exec(select(UserNotification))).all() == []

    async def test_execute_assigns_with_one_summary_and_is_idempotent(
        self, db: AsyncSession, admin_user: User
    ):
        from scripts.backfill_followup_assignees import run

        carrier = await _setup(db, admin_user)

        first = await run(db, client_id=carrier.id, execute=True)
        second = await run(db, client_id=carrier.id, execute=True)

        assert (first.assigned, first.summaries_sent) == (3, 1)
        assert (second.assigned, second.summaries_sent) == (0, 0)
        tasks = (await db.exec(select(Task).where(Task.client_id == carrier.id))).all()
        assert all(t.assignee_ids == [admin_user.id] for t in tasks)
        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == admin_user.id
                )
            )
        ).all()
        assert len(notes) == 1
        assert notes[0].message == "3 follow-up tasks were assigned to you."
