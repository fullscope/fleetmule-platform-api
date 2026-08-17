"""The scheduled-retry promise: what gets queued, and what must not.

A retry is offered when a state portal — not the operator's data — is why a
permit request failed. These tests pin the behaviour that makes that promise
safe to keep: it never stacks two runs against the same portal, it stops being
kept once the operator succeeds on their own, and the sweep hands each job out
exactly once.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitRetryStatus, PermitType
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.permit_retry_service import (
    MAX_RETRY_DELAY_MINUTES,
    MIN_RETRY_DELAY_MINUTES,
    STRANDED_RETRY_JOB_TIMEOUT,
    cancel_pending_retries_for,
    cancel_retry_job,
    claim_due_retry_jobs,
    list_active_retry_jobs,
    reap_stranded_retry_jobs,
    schedule_retry,
)


def _utc(value: datetime) -> datetime:
    """Read a stored timestamp as UTC.

    Tests run on SQLite, which has no timezone-aware storage and hands the
    value back naive. Postgres returns it aware. Normalising here keeps these
    assertions about *when* the retry is due rather than about the backend.
    """
    return value if value.tzinfo else value.replace(tzinfo=UTC)


async def _carrier_and_vehicle(db: AsyncSession) -> tuple[Client, Vehicle]:
    carrier = Client(name="Retry Test Carrier LLC", usdot_number="7770001")
    await carrier.save(db)
    vehicle = Vehicle(client_id=carrier.id, unit_number="104")
    await vehicle.save(db)
    return carrier, vehicle


async def _new_vehicle(db: AsyncSession, carrier: Client, unit_number: str) -> Vehicle:
    vehicle = Vehicle(client_id=carrier.id, unit_number=unit_number)
    await vehicle.save(db)
    return vehicle


async def _schedule(db, carrier, vehicle, **kwargs):
    return await schedule_retry(
        db,
        carrier_id=carrier.id,
        vehicle_id=vehicle.id,
        permit_type=PermitType.oregon,
        user_id=None,
        **kwargs,
    )


class TestScheduleRetry:
    async def test_schedules_for_the_requested_delay(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        before = datetime.now(UTC)

        job = await _schedule(db, carrier, vehicle, delay_minutes=30)

        assert job.status == PermitRetryStatus.pending
        assert job.celery_task_id is None
        delay = _utc(job.scheduled_for) - before
        assert timedelta(minutes=29) < delay < timedelta(minutes=31)

    async def test_clamps_an_out_of_range_delay(self, db: AsyncSession):
        """A caller cannot ask us to hammer a portal that is still down."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        now = datetime.now(UTC)

        immediate = await _schedule(db, carrier, vehicle, delay_minutes=0)
        assert _utc(immediate.scheduled_for) >= now + timedelta(
            minutes=MIN_RETRY_DELAY_MINUTES - 1
        )

        await cancel_retry_job(db, immediate)
        distant = await _schedule(db, carrier, vehicle, delay_minutes=999_999)
        assert _utc(distant.scheduled_for) <= now + timedelta(
            minutes=MAX_RETRY_DELAY_MINUTES + 1
        )

    async def test_second_request_returns_the_same_job(self, db: AsyncSession):
        """Two enrollments running at once on a state portal is the bug we are
        avoiding everywhere else — a double-click must not create one."""
        carrier, vehicle = await _carrier_and_vehicle(db)

        first = await _schedule(db, carrier, vehicle)
        second = await _schedule(db, carrier, vehicle)

        assert second.id == first.id
        assert len(await list_active_retry_jobs(db, carrier_id=carrier.id)) == 1

    async def test_a_different_portal_gets_its_own_job(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)

        oregon = await _schedule(db, carrier, vehicle)
        kentucky = await schedule_retry(
            db,
            carrier_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            user_id=None,
        )

        assert kentucky.id != oregon.id


class TestSupersede:
    async def test_a_manual_success_drops_the_pending_retry(self, db: AsyncSession):
        """Re-running an enrollment the portal already accepted duplicates it."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)

        dropped = await cancel_pending_retries_for(
            db,
            carrier_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
        )

        assert dropped == 1
        await db.refresh(job)
        assert job.status == PermitRetryStatus.cancelled

    async def test_leaves_another_vehicles_retry_alone(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        other = Vehicle(client_id=carrier.id, unit_number="205")
        await other.save(db)
        await _schedule(db, carrier, vehicle)
        untouched = await schedule_retry(
            db,
            carrier_id=carrier.id,
            vehicle_id=other.id,
            permit_type=PermitType.oregon,
            user_id=None,
        )

        await cancel_pending_retries_for(
            db,
            carrier_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
        )

        await db.refresh(untouched)
        assert untouched.status == PermitRetryStatus.pending


class TestClaimDueJobs:
    async def test_ignores_a_job_whose_moment_has_not_come(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        await _schedule(db, carrier, vehicle, delay_minutes=30)

        assert await claim_due_retry_jobs(db) == []

    async def test_claims_a_due_job_once(self, db: AsyncSession):
        """Marking before dispatch is what stops two overlapping sweeps from
        running the same permit request twice."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.scheduled_for = datetime.now(UTC) - timedelta(minutes=1)
        await job.save(db)

        first = await claim_due_retry_jobs(db)
        second = await claim_due_retry_jobs(db)

        assert [j.id for j in first] == [job.id]
        assert second == []
        assert first[0].status == PermitRetryStatus.dispatched
        assert first[0].dispatched_at is not None

    async def test_a_cancelled_job_is_never_claimed(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.scheduled_for = datetime.now(UTC) - timedelta(minutes=1)
        await job.save(db)
        await cancel_retry_job(db, job)

        assert await claim_due_retry_jobs(db) == []

    async def test_two_sequential_claims_never_return_the_same_job(
        self, db: AsyncSession
    ):
        """B3: the claim is one transaction — SELECT ... FOR UPDATE SKIP
        LOCKED, mutate, commit once — so a job claimed by one sweep can never
        be handed out again by a later sweep. This is the portable half of
        the guarantee: SQLite has no row-level locking, so it cannot exercise
        the SKIP LOCKED concurrency behaviour itself (that only matters
        against Postgres, where two *overlapping* sweeps race), but it does
        prove the claim-once, single-commit semantics that make repeat
        claims impossible in the first place.
        """
        carrier, vehicle = await _carrier_and_vehicle(db)
        jobs = []
        for i in range(3):
            other_vehicle = (
                vehicle
                if i == 0
                else await _new_vehicle(db, carrier, unit_number=f"20{i}")
            )
            job = await _schedule(db, carrier, other_vehicle)
            job.scheduled_for = datetime.now(UTC) - timedelta(minutes=1)
            await job.save(db)
            jobs.append(job)

        first_batch = await claim_due_retry_jobs(db, limit=2)
        second_batch = await claim_due_retry_jobs(db, limit=2)

        first_ids = {j.id for j in first_batch}
        second_ids = {j.id for j in second_batch}
        assert len(first_ids) == 2
        assert first_ids.isdisjoint(second_ids)
        assert all(j.status == PermitRetryStatus.dispatched for j in first_batch)

    async def test_claim_commits_exactly_once_for_the_whole_batch(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        """Regression guard for the bug: the old implementation called
        ``.save()`` per row, which commits once per job. A correct
        implementation commits the whole claimed batch in a single
        transaction.

        This is a deliberately white-box test — it spies on
        ``db.commit`` (an implementation detail, not an observable outcome)
        because "one commit per batch" is exactly the property the old
        per-row ``.save()`` bug violated and no black-box assertion on the
        returned jobs can distinguish "committed once" from "committed once
        per row that all happened to succeed". Pinning the mechanism here is
        intentional, not an accident of how the test was written.
        """
        carrier, vehicle = await _carrier_and_vehicle(db)
        other_vehicle = await _new_vehicle(db, carrier, unit_number="301")
        for v in (vehicle, other_vehicle):
            job = await _schedule(db, carrier, v)
            job.scheduled_for = datetime.now(UTC) - timedelta(minutes=1)
            await job.save(db)

        commit_calls = 0
        original_commit = db.commit

        async def counting_commit(*args, **kwargs):
            nonlocal commit_calls
            commit_calls += 1
            return await original_commit(*args, **kwargs)

        monkeypatch.setattr(db, "commit", counting_commit)

        claimed = await claim_due_retry_jobs(db)

        assert len(claimed) == 2
        assert commit_calls == 1


class TestReapStrandedJobs:
    """B3 review follow-up: a sweep worker can die between claim_due_retry_
    jobs' commit (status=dispatched) and writing back celery_task_id in
    _process_permit_retries, stranding the job dispatched-with-no-task-id
    forever. reap_stranded_retry_jobs is the recovery for that window."""

    async def test_a_stranded_dispatched_job_is_reset_to_pending(
        self, db: AsyncSession
    ):
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.celery_task_id = None
        job.dispatched_at = (
            datetime.now(UTC) - STRANDED_RETRY_JOB_TIMEOUT - timedelta(minutes=1)
        )
        await job.save(db)

        reaped = await reap_stranded_retry_jobs(db)

        assert reaped == 1
        await db.refresh(job)
        assert job.status == PermitRetryStatus.pending
        assert job.dispatched_at is None

    async def test_a_dispatched_job_with_a_task_id_is_left_alone(
        self, db: AsyncSession
    ):
        """A job that was actually handed off to Celery — even one still
        running well past the stranded timeout — must not be reset back to
        pending, or the sweep would dispatch a second, concurrent run of a
        job that is already in flight."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.celery_task_id = "task-still-running"
        job.dispatched_at = (
            datetime.now(UTC) - STRANDED_RETRY_JOB_TIMEOUT - timedelta(minutes=1)
        )
        await job.save(db)

        reaped = await reap_stranded_retry_jobs(db)

        assert reaped == 0
        await db.refresh(job)
        assert job.status == PermitRetryStatus.dispatched
        assert job.celery_task_id == "task-still-running"

    async def test_a_recently_stranded_job_is_left_alone(self, db: AsyncSession):
        """Inside the timeout window, a missing celery_task_id is just the
        normal in-flight gap between the claim commit and the send_task
        write — not yet evidence the worker died."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.celery_task_id = None
        job.dispatched_at = datetime.now(UTC) - timedelta(minutes=1)
        await job.save(db)

        reaped = await reap_stranded_retry_jobs(db)

        assert reaped == 0
        await db.refresh(job)
        assert job.status == PermitRetryStatus.dispatched

    async def test_a_pending_job_is_not_touched(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)

        reaped = await reap_stranded_retry_jobs(db)

        assert reaped == 0
        await db.refresh(job)
        assert job.status == PermitRetryStatus.pending

    async def test_reaping_lets_the_same_sweep_reclaim_the_job(self, db: AsyncSession):
        """The point of reaping before claiming in the same sweep: a
        stranded job whose scheduled_for is already in the past is
        immediately eligible again, not stuck for another full sweep
        interval."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.celery_task_id = None
        job.scheduled_for = datetime.now(UTC) - timedelta(minutes=20)
        job.dispatched_at = (
            datetime.now(UTC) - STRANDED_RETRY_JOB_TIMEOUT - timedelta(minutes=1)
        )
        await job.save(db)

        await reap_stranded_retry_jobs(db)
        reclaimed = await claim_due_retry_jobs(db)

        assert [j.id for j in reclaimed] == [job.id]
        assert reclaimed[0].status == PermitRetryStatus.dispatched


class TestListActive:
    async def test_a_long_finished_retry_falls_out_of_the_list(self, db: AsyncSession):
        """The web client reopens a modal from this list — yesterday's retries
        must not be in it."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.dispatched_at = datetime.now(UTC) - timedelta(hours=6)
        await job.save(db)

        assert await list_active_retry_jobs(db, carrier_id=carrier.id) == []

    async def test_a_just_dispatched_retry_is_listed(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _schedule(db, carrier, vehicle)
        job.status = PermitRetryStatus.dispatched
        job.dispatched_at = datetime.now(UTC)
        job.celery_task_id = "task-abc"
        await job.save(db)

        listed = await list_active_retry_jobs(db, carrier_id=carrier.id)

        assert [j.celery_task_id for j in listed] == ["task-abc"]

    async def test_scoped_to_the_requesting_carrier(self, db: AsyncSession):
        carrier, vehicle = await _carrier_and_vehicle(db)
        await _schedule(db, carrier, vehicle)
        other = Client(name="Other Carrier LLC", usdot_number="7770002")
        await other.save(db)

        assert await list_active_retry_jobs(db, carrier_id=other.id) == []


@pytest.mark.parametrize(
    "status",
    [PermitRetryStatus.dispatched, PermitRetryStatus.cancelled],
)
async def test_cancel_only_touches_a_pending_job(
    db: AsyncSession, status: PermitRetryStatus
):
    """A dispatched retry is already driving a browser; killing it mid-
    enrollment is how a duplicate portal registration happens."""
    carrier, vehicle = await _carrier_and_vehicle(db)
    job = await _schedule(db, carrier, vehicle)
    job.status = status
    await job.save(db)

    result = await cancel_retry_job(db, job)

    assert result.status == status
