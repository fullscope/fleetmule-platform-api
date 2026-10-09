"""Blocked candidates and flagged screenings become owned, assigned work.

The invariants under test are the ones that make this safe to run unattended:
it does nothing until a carrier opts in, it produces the same rows on a second
run, and every task it creates has somebody's name on it.
"""

from datetime import UTC, date, datetime

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import agent_task_service
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services import agent_work

ENABLED = {"assistant": {"agent_tasks_enabled": True}}


async def _carrier(db: AsyncSession, *, usdot: str, settings: dict | None) -> Client:
    carrier = Client(
        name="Agent Work Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings=settings,
    )
    await carrier.save(db)
    return carrier


async def _candidate(
    db: AsyncSession, carrier_id: int, *, with_cdl: bool = False, **overrides
) -> Driver:
    """A candidate blocked on carrier-owned reasons (no licence, no DOB).

    ``with_cdl`` files a CDL document, because a missing one is itself a
    carrier-owned reason — a test that means "blocked on exactly one thing"
    has to say so.
    """
    fields = {
        "client_id": carrier_id,
        "first_name": "Dana",
        "last_name": "Reyes",
        "status": DriverStatus.lead,
    }
    fields.update(overrides)
    candidate = Driver(**fields)
    await candidate.save(db)
    if with_cdl:
        await EntityDocument(
            client_id=carrier_id,
            entity_type=EntityType.driver,
            entity_id=candidate.id,
            document_type="CDL Front",
            status=DocumentStatus.valid,
        ).save(db)
    await DriverApplication(
        driver_id=candidate.id,
        ssn_encrypted="enc:x",
        fcra_consent=True,
        psp_consent=True,
        drug_alcohol_consent=True,
        clearinghouse_consent=True,
    ).save(db)
    return candidate


async def _tasks(db: AsyncSession, carrier_id: int) -> list[Task]:
    result = await db.exec(select(Task).where(Task.client_id == carrier_id))
    return list(result.all())


class TestTheCarrierGate:
    @pytest.mark.asyncio
    async def test_nothing_happens_until_a_carrier_opts_in(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100001", settings=None)
        await _candidate(db, carrier.id)

        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts == {"created": 0, "closed": 0, "capped": 0}
        assert await _tasks(db, carrier.id) == []


#: Event agents on, agent tasks left at their default (off): the event handlers
#: open blocked and stall work, and nothing here may create any.
EVENTS_ONLY = {"assistant": {"event_agents_enabled": True}}


async def _handler_task(
    db: AsyncSession, carrier_id: int, candidate: Driver, key: str
) -> Task:
    """Open a task the way the event handlers do: same key, no assignee."""
    task, _ = await agent_task_service.create_or_touch(
        db,
        client_id=carrier_id,
        dedup_key=key,
        title="Opened by an event handler",
        description="",
        module="hiring",
        linked_entity_type="driver",
        linked_entity_id=candidate.id,
        source_row="domain_event:1",
    )
    return task


async def _fix_application_step(candidate: Driver, db: AsyncSession) -> None:
    candidate.license_number = "D1234567"
    candidate.license_state = "IL"
    candidate.date_of_birth = date(1990, 4, 2)
    await candidate.save(db)


class TestClosingDoesNotWaitForTheSwitch:
    """ISSUE-06: work the event handlers open has to close when it clears.

    Those handlers answer to ``event_agents_enabled``; the reconciliation that
    closes their work used to answer to ``agent_tasks_enabled`` as a whole, so
    on a carrier with only the first switched on — the shape the defaults and
    the settings page allowed — every such task stayed open for good.
    """

    @pytest.mark.asyncio
    async def test_a_blocked_task_closes_once_its_reason_clears(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100030", settings=EVENTS_ONLY)
        candidate = await _candidate(db, carrier.id, with_cdl=True)
        task = await _handler_task(
            db,
            carrier.id,
            candidate,
            agent_task_service.blocked_key(
                candidate.id, "application", "missing_license"
            ),
        )

        still_blocked = await agent_work.sync_blocked_candidate_tasks(
            db, carrier=carrier
        )
        assert still_blocked == {"created": 0, "closed": 0, "capped": 0}
        await db.refresh(task)
        assert task.status != TaskStatus.done

        await _fix_application_step(candidate, db)
        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts == {"created": 0, "closed": 1, "capped": 0}
        await db.refresh(task)
        assert task.status == TaskStatus.done
        # Closing is all it may do: the switch that creates work is still off.
        assert [t.id for t in await _tasks(db, carrier.id)] == [task.id]

    @pytest.mark.asyncio
    async def test_a_reach_out_task_closes_once_its_step_moves(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100031", settings=EVENTS_ONLY)
        candidate = await _candidate(db, carrier.id, with_cdl=True)
        task = await _handler_task(
            db,
            carrier.id,
            candidate,
            agent_work.stall_key(candidate.id, "application", datetime.now(UTC)),
        )

        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)
        await db.refresh(task)
        assert task.status != TaskStatus.done

        await _fix_application_step(candidate, db)
        counts = await agent_work.sync_blocked_candidate_tasks(
            db, carrier=carrier, candidates=[candidate]
        )

        assert counts["closed"] == 1
        await db.refresh(task)
        assert task.status == TaskStatus.done

    @pytest.mark.asyncio
    async def test_a_reach_out_task_from_an_earlier_week_closes_too(
        self, db: AsyncSession, admin_user: User
    ):
        """The key carries the week it was opened in; closing must not care."""
        carrier = await _carrier(db, usdot="AW100032", settings=EVENTS_ONLY)
        candidate = await _candidate(db, carrier.id, with_cdl=True)
        task = await _handler_task(
            db,
            carrier.id,
            candidate,
            agent_work.stall_key(
                candidate.id, "application", datetime(2026, 1, 5, tzinfo=UTC)
            ),
        )

        await _fix_application_step(candidate, db)
        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        await db.refresh(task)
        assert task.status == TaskStatus.done

    @pytest.mark.asyncio
    async def test_work_for_somebody_elses_reason_stays_open_while_it_holds(
        self, db: AsyncSession, admin_user: User
    ):
        """The handler opens work for any owner's reason; the sync creates it
        only for the carrier's. Closing has to read the unfiltered answer, or a
        driver-owned block is closed the first time the sync runs — with the
        switch on as much as off."""
        carrier = await _carrier(db, usdot="AW100033", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(
            db,
            carrier.id,
            with_cdl=True,
            license_number="D1",
            license_state="IL",
            date_of_birth=date(1990, 4, 2),
        )
        application = (
            await db.exec(
                select(DriverApplication).where(
                    DriverApplication.driver_id == candidate.id
                )
            )
        ).one()
        application.fcra_consent = False  # driver-owned: consents_pending
        await application.save(db)
        task = await _handler_task(
            db,
            carrier.id,
            candidate,
            agent_task_service.blocked_key(
                candidate.id, "consents", "consents_pending"
            ),
        )

        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts["closed"] == 0
        await db.refresh(task)
        assert task.status != TaskStatus.done

    @pytest.mark.asyncio
    async def test_a_carrier_holding_no_work_is_left_alone(
        self, db: AsyncSession, admin_user: User
    ):
        """The cheap path every carrier without the switch takes daily."""
        carrier = await _carrier(db, usdot="AW100034", settings=EVENTS_ONLY)
        await _candidate(db, carrier.id)

        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts == {"created": 0, "closed": 0, "capped": 0}
        assert await _tasks(db, carrier.id) == []


class TestBlockedCandidatesBecomeWork:
    @pytest.mark.asyncio
    async def test_a_blocked_candidate_gets_an_assigned_task(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100002", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts["created"] >= 1
        tasks = await _tasks(db, carrier.id)
        for task in tasks:
            assert task.created_source == TaskCreatedSource.ai_agent
            assert task.linked_entity_id == candidate.id
            # The whole point: no task without an owner.
            assert task.assignee_ids
            assert task.ai_dedup_key.startswith(f"blocked:{candidate.id}:")

    @pytest.mark.asyncio
    async def test_a_second_run_produces_the_same_rows(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100003", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await _candidate(db, carrier.id)

        first = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)
        before = {t.id for t in await _tasks(db, carrier.id)}
        second = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)
        after = {t.id for t in await _tasks(db, carrier.id)}

        assert first["created"] >= 1
        assert second["created"] == 0
        assert before == after

    @pytest.mark.asyncio
    async def test_the_task_closes_when_its_reason_clears(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100004", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id, with_cdl=True)
        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        # Fix what was missing.
        candidate.license_number = "D1234567"
        candidate.license_state = "IL"
        candidate.date_of_birth = date(1990, 4, 2)
        await candidate.save(db)
        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts["closed"] >= 1
        remaining = [
            t for t in await _tasks(db, carrier.id) if t.status != TaskStatus.done
        ]
        assert remaining == []

    @pytest.mark.asyncio
    async def test_only_carrier_owned_reasons_become_work(
        self, db: AsyncSession, admin_user: User
    ):
        """A driver-owned reason is real, and still not somebody's to-do item.

        Put on a carrier employee's list it would sit there unactionable until
        they closed it unread, which is how a task list stops being trusted.
        """
        carrier = await _carrier(db, usdot="AW100005", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(
            db,
            carrier.id,
            with_cdl=True,
            license_number="D1",
            license_state="IL",
            date_of_birth=date(1990, 4, 2),
        )
        application = (
            await db.exec(
                select(DriverApplication).where(
                    DriverApplication.driver_id == candidate.id
                )
            )
        ).one()
        application.fcra_consent = False  # driver-owned: consents_pending
        await application.save(db)

        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        assert counts["created"] == 0

    @pytest.mark.asyncio
    async def test_a_first_enable_is_capped(self, db: AsyncSession, admin_user: User):
        carrier = await _carrier(db, usdot="AW100006", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        for i in range(4):
            await _candidate(db, carrier.id, first_name=f"C{i}")

        counts = await agent_work.sync_blocked_candidate_tasks(
            db, carrier=carrier, cap=2
        )

        assert counts["created"] == 2
        assert counts["capped"] >= 1


class TestScoping:
    @pytest.mark.asyncio
    async def test_a_single_candidate_call_leaves_other_candidates_alone(
        self, db: AsyncSession, admin_user: User
    ):
        """The post-save path passes one candidate; the sweep passes all.

        Closing is computed from one query for the whole carrier, so without a
        scope check the single-candidate call would treat everybody else's open
        work as stale — it did not consider them, so none of their keys are in
        what it wanted. A sweep widens that scope deliberately (it *has* looked
        at everyone); this call must not.
        """
        carrier = await _carrier(db, usdot="AW100015", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        one = await _candidate(db, carrier.id, first_name="One")
        two = await _candidate(db, carrier.id, first_name="Two")
        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)
        before = {
            t.ai_dedup_key
            for t in await _tasks(db, carrier.id)
            if t.status != TaskStatus.done
        }
        assert any(k.startswith(f"blocked:{two.id}:") for k in before)

        # Re-run for one candidate only, nothing about them changed.
        counts = await agent_work.sync_blocked_candidate_tasks(
            db, carrier=carrier, candidates=[one]
        )

        assert counts["closed"] == 0
        after = {
            t.ai_dedup_key
            for t in await _tasks(db, carrier.id)
            if t.status != TaskStatus.done
        }
        assert after == before

    @pytest.mark.asyncio
    async def test_the_key_uses_the_reasons_own_step(
        self, db: AsyncSession, admin_user: User
    ):
        """Not "whatever step is next", which moves as the pipeline moves."""
        carrier = await _carrier(db, usdot="AW100016", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id, with_cdl=True)

        await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

        keys = {t.ai_dedup_key for t in await _tasks(db, carrier.id)}
        # Missing licence and date of birth are application-step reasons.
        assert keys == {
            f"blocked:{candidate.id}:application:missing_license",
            f"blocked:{candidate.id}:application:missing_dob",
        }


class TestAssigneeResolution:
    @pytest.mark.asyncio
    async def test_the_last_human_actor_gets_it(
        self, db: AsyncSession, admin_user: User, test_user: User
    ):
        carrier = await _carrier(db, usdot="AW100007", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=admin_user,
        )
        candidate = await _candidate(db, carrier.id)
        await CandidateActivity(
            driver_id=candidate.id,
            type="note",
            description="Called the driver",
            actor_id=str(test_user.id),
        ).save(db)

        assignees = await agent_work.resolve_assignee_ids(
            db, driver=candidate, carrier=carrier
        )

        assert assignees == [test_user.id]

    @pytest.mark.asyncio
    async def test_someone_who_left_the_carrier_does_not_get_it(
        self, db: AsyncSession, admin_user: User, test_user: User
    ):
        """The activity row has no carrier of its own, so membership is checked.

        Without it, work is assigned to whoever last touched the candidate —
        including somebody who has since left, or never belonged here.
        """
        carrier = await _carrier(db, usdot="AW100008", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)
        await CandidateActivity(
            driver_id=candidate.id,
            type="note",
            description="Acted before leaving",
            actor_id=str(test_user.id),  # never given a role on this carrier
        ).save(db)

        assignees = await agent_work.resolve_assignee_ids(
            db, driver=candidate, carrier=carrier
        )

        assert assignees == [admin_user.id]

    @pytest.mark.asyncio
    async def test_a_non_numeric_actor_is_skipped_not_crashed(
        self, db: AsyncSession, admin_user: User
    ):
        """``actor_id`` is a free-text column, not a user foreign key."""
        carrier = await _carrier(db, usdot="AW100009", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)
        await CandidateActivity(
            driver_id=candidate.id,
            type="note",
            description="Written by something that is not a user",
            actor_id="system:importer",
        ).save(db)

        assignees = await agent_work.resolve_assignee_ids(
            db, driver=candidate, carrier=carrier
        )

        assert assignees == [admin_user.id]


class TestFlaggedScreenings:
    @pytest.mark.asyncio
    async def test_a_flagged_screening_becomes_work_carrying_the_verdict(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100010", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        created = await agent_work.create_flagged_screening_task(
            db,
            driver=candidate,
            screening_type="mvr",
            document_id=31,
            summary="Three violations in 24 months.",
        )

        assert created is True
        task = (await _tasks(db, carrier.id))[0]
        assert task.ai_dedup_key == agent_task_service.screening_key(
            candidate.id, "mvr", 31
        )
        assert "Three violations" in task.description
        assert task.assignee_ids == [admin_user.id]

    @pytest.mark.asyncio
    async def test_a_flag_with_no_document_creates_nothing(
        self, db: AsyncSession, admin_user: User
    ):
        """No provable source row, and a key that would collapse.

        ``screen:42:mvr:None`` is one key for every document-less flag on that
        driver, so the second would silently never appear.
        """
        carrier = await _carrier(db, usdot="AW100011", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        created = await agent_work.create_flagged_screening_task(
            db,
            driver=candidate,
            screening_type="mvr",
            document_id=None,
            summary="x",
        )

        assert created is False
        assert await _tasks(db, carrier.id) == []

    @pytest.mark.asyncio
    async def test_screening_types_without_a_report_document_are_reported(
        self, db: AsyncSession, admin_user: User, caplog: pytest.LogCaptureFixture
    ):
        """CDL and Clearinghouse reviews have no report-document FK.

        They reach the flag path and create nothing, which is correct — but it
        has to be findable, or "no task" reads as "nothing was flagged".
        """
        carrier = await _carrier(db, usdot="AW100017", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        with caplog.at_level("INFO"):
            created = await agent_work.create_flagged_screening_task(
                db,
                driver=candidate,
                screening_type="clearinghouse",
                document_id=None,
                summary="x",
            )

        assert created is False
        assert "flagged_screening_without_document" in caplog.text

    @pytest.mark.asyncio
    async def test_re_reviewing_the_same_report_creates_one_task(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100012", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        first = await agent_work.create_flagged_screening_task(
            db, driver=candidate, screening_type="mvr", document_id=31, summary="x"
        )
        second = await agent_work.create_flagged_screening_task(
            db, driver=candidate, screening_type="mvr", document_id=31, summary="x"
        )

        assert first is True
        assert second is False
        assert len(await _tasks(db, carrier.id)) == 1

    @pytest.mark.asyncio
    async def test_a_new_report_is_new_work(self, db: AsyncSession, admin_user: User):
        """A re-run produces a different document, and a real second review."""
        carrier = await _carrier(db, usdot="AW100013", settings=ENABLED)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        await agent_work.create_flagged_screening_task(
            db, driver=candidate, screening_type="mvr", document_id=31, summary="x"
        )
        created = await agent_work.create_flagged_screening_task(
            db, driver=candidate, screening_type="mvr", document_id=32, summary="x"
        )

        assert created is True
        assert len(await _tasks(db, carrier.id)) == 2

    @pytest.mark.asyncio
    async def test_it_respects_the_carrier_gate(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, usdot="AW100014", settings=None)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        candidate = await _candidate(db, carrier.id)

        created = await agent_work.create_flagged_screening_task(
            db, driver=candidate, screening_type="mvr", document_id=31, summary="x"
        )

        assert created is False
