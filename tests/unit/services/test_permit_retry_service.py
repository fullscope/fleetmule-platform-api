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
    cancel_pending_retries_for,
    cancel_retry_job,
    claim_due_retry_jobs,
    list_active_retry_jobs,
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
