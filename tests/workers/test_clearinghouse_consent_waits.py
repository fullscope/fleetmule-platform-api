"""A full query waiting on driver consent is never given up on by the poll.

Production 2026-10 (B3-01): the 7-day sweep set ``consent_requested`` rows to
``error`` while their query was still open at FMCSA — 114 rows platform-wide.
The poll then stopped watching them, so a late consent was lost; they could not
be cancelled; and a re-run filed a second query (driver 9004 had four in twelve
days).

Covered here, against a real session rather than mocks so the sweep's SQL is
what is exercised:
  - a week-old consent wait stays ``consent_requested`` and gets exactly one
    "still waiting" timeline entry, however many cycles run;
  - a check stuck in ``dispatched`` is still swept, now with a stored reason;
  - each cycle checks at most ``MAX_QUERIES_PER_CYCLE`` queries and a backlog
    rotates rather than starving.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import (
    ClearinghouseQueryType,
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    Driver,
)
from sqlmodel import select

from src.workers.tasks.clearinghouse_consent_poll import (
    CONSENT_WAITING_ACTIVITY,
    MAX_QUERIES_PER_CYCLE,
    STUCK_DISPATCH_MESSAGE,
    _poll_clearinghouse_consents,
    _select_cycle_batch,
)


async def _carrier(db) -> Carrier:
    carrier = Carrier(
        name="Consent Wait Carrier",
        usdot_number="CHWAIT01",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _waiting_driver(db, carrier, *, days_ago: int, query_id: str) -> Driver:
    requested = datetime.now(UTC) - timedelta(days=days_ago)
    driver = Driver(
        client_id=carrier.id,
        first_name="Waiting",
        last_name="Driver",
        clearinghouse_query_type=ClearinghouseQueryType.full,
        clearinghouse_status=ClearinghouseStatus.consent_requested,
        clearinghouse_submission_status=ClearinghouseSubmissionStatus.consent_requested,
        clearinghouse_result=ClearinghouseResult.pending,
        clearinghouse_query_id=query_id,
        clearinghouse_requested_at=requested,
        clearinghouse_queried_at=requested,
    )
    await driver.save(db)
    return driver


def _still_pending(query_id: str, *, indeterminate: bool = False):
    return SimpleNamespace(
        query_id=query_id,
        resolved=False,
        result=None,
        screenshot_bytes=None,
        pdf_bytes=None,
        indeterminate=indeterminate,
    )


async def _poll(db, pending_results):
    @asynccontextmanager
    async def _session():
        yield db

    service = MagicMock()
    service.is_configured.return_value = True
    service.check_pending_queries = AsyncMock(return_value=pending_results)

    with (
        patch(
            "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
            new=_session,
        ),
        patch(
            "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
            return_value=service,
        ),
        patch(
            "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
            new=AsyncMock(return_value="s3://ch/card.png"),
        ),
    ):
        await _poll_clearinghouse_consents()
    return service


async def _activities(db, driver_id: int, activity_type: str):
    rows = await db.exec(
        select(CandidateActivity).where(
            CandidateActivity.driver_id == driver_id,
            CandidateActivity.type == activity_type,
        )
    )
    return list(rows.all())


class TestConsentWaitIsNeverExpired:
    async def test_month_old_wait_stays_consent_requested(self, db):
        carrier = await _carrier(db)
        driver = await _waiting_driver(db, carrier, days_ago=30, query_id="q-30")

        await _poll(db, [_still_pending("q-30")])

        await db.refresh(driver)
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.consent_requested
        )
        assert driver.clearinghouse_status == ClearinghouseStatus.consent_requested
        assert driver.clearinghouse_result == ClearinghouseResult.pending
        assert driver.clearinghouse_query_id == "q-30"
        assert await _activities(db, driver.id, "clearinghouse_expired") == []

    async def test_long_wait_is_noted_once_across_cycles(self, db):
        carrier = await _carrier(db)
        driver = await _waiting_driver(db, carrier, days_ago=9, query_id="q-9")

        await _poll(db, [_still_pending("q-9")])
        await _poll(db, [_still_pending("q-9")])

        noted = await _activities(db, driver.id, CONSENT_WAITING_ACTIVITY)
        assert len(noted) == 1
        assert noted[0].metadata_["query_id"] == "q-9"
        assert noted[0].metadata_["days_waiting"] == 9
        assert "Still waiting" in noted[0].description

    async def test_a_new_query_gets_its_own_note(self, db):
        """Keyed to the query: a re-run after a cancel is a new wait."""
        carrier = await _carrier(db)
        driver = await _waiting_driver(db, carrier, days_ago=8, query_id="q-old")
        await _poll(db, [_still_pending("q-old")])

        driver.clearinghouse_query_id = "q-new"
        await driver.save(db)
        await _poll(db, [_still_pending("q-new")])

        noted = await _activities(db, driver.id, CONSENT_WAITING_ACTIVITY)
        assert {a.metadata_["query_id"] for a in noted} == {"q-old", "q-new"}

    async def test_recent_wait_is_not_noted(self, db):
        carrier = await _carrier(db)
        driver = await _waiting_driver(db, carrier, days_ago=3, query_id="q-3")

        await _poll(db, [_still_pending("q-3")])

        assert await _activities(db, driver.id, CONSENT_WAITING_ACTIVITY) == []

    async def test_unconfirmed_wait_is_not_noted(self, db):
        """Only a card the portal showed as still pending counts — not one we
        could not read, nor one missing from the results."""
        carrier = await _carrier(db)
        unreadable = await _waiting_driver(db, carrier, days_ago=10, query_id="q-u")
        missing = await _waiting_driver(db, carrier, days_ago=10, query_id="q-m")

        await _poll(db, [_still_pending("q-u", indeterminate=True)])

        for driver in (unreadable, missing):
            assert await _activities(db, driver.id, CONSENT_WAITING_ACTIVITY) == []


class TestStuckDispatchIsStillSwept:
    async def test_dispatch_that_never_finished_becomes_error_with_reason(self, db):
        carrier = await _carrier(db)
        queued = datetime.now(UTC) - timedelta(days=8)
        driver = Driver(
            client_id=carrier.id,
            first_name="Stuck",
            last_name="Dispatch",
            clearinghouse_status=ClearinghouseStatus.dispatched,
            clearinghouse_submission_status=ClearinghouseSubmissionStatus.dispatched,
            clearinghouse_queried_at=queued,
        )
        await driver.save(db)

        await _poll(db, [])

        await db.refresh(driver)
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.error
        )
        assert driver.clearinghouse_status == ClearinghouseStatus.error
        assert driver.clearinghouse_error_message == STUCK_DISPATCH_MESSAGE
        swept = await _activities(db, driver.id, "clearinghouse_expired")
        assert len(swept) == 1
        assert swept[0].metadata_["reason"] == "dispatch_never_finished"


class _FakeRedis:
    """Just enough of redis-py's hash + pipeline API for the rotation."""

    def __init__(self):
        self.hashes: dict[str, dict[str, str]] = {}

    def hgetall(self, key):
        return {k.encode(): v.encode() for k, v in self.hashes.get(key, {}).items()}

    def pipeline(self):
        return self

    def hset(self, key, mapping):
        self.hashes.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})

    def hdel(self, key, *fields):
        for field in fields:
            self.hashes.get(key, {}).pop(field, None)

    def execute(self):
        return []


class TestCycleBatch:
    def _drivers(self, count: int):
        return [SimpleNamespace(id=i) for i in range(1, count + 1)]

    def test_small_backlog_is_checked_whole(self):
        drivers = self._drivers(5)
        assert _select_cycle_batch(drivers, _FakeRedis(), datetime.now(UTC)) == (
            drivers
        )

    def test_large_backlog_rotates_least_recently_checked_first(self):
        redis = _FakeRedis()
        drivers = self._drivers(MAX_QUERIES_PER_CYCLE + 10)
        t0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)

        first = _select_cycle_batch(drivers, redis, t0)
        second = _select_cycle_batch(drivers, redis, t0 + timedelta(minutes=8))

        assert len(first) == MAX_QUERIES_PER_CYCLE
        assert [d.id for d in first] == list(range(1, MAX_QUERIES_PER_CYCLE + 1))
        # The ten left over go first next cycle, then the oldest of the rest.
        assert [d.id for d in second[:10]] == list(
            range(MAX_QUERIES_PER_CYCLE + 1, MAX_QUERIES_PER_CYCLE + 11)
        )
        assert len(second) == MAX_QUERIES_PER_CYCLE

    def test_resolved_drivers_are_pruned_from_the_rotation(self):
        redis = _FakeRedis()
        drivers = self._drivers(MAX_QUERIES_PER_CYCLE + 5)
        now = datetime.now(UTC)
        _select_cycle_batch(drivers, redis, now)

        _select_cycle_batch(drivers[2:], redis, now + timedelta(minutes=8))

        stored = redis.hashes["clearinghouse:consent_poll:last_checked"]
        assert "1" not in stored and "2" not in stored

    def test_redis_failure_still_caps_the_cycle(self):
        broken = MagicMock()
        broken.hgetall.side_effect = ConnectionError("down")
        broken.pipeline.side_effect = ConnectionError("down")
        drivers = self._drivers(MAX_QUERIES_PER_CYCLE + 3)

        batch = _select_cycle_batch(drivers, broken, datetime.now(UTC))

        assert len(batch) == MAX_QUERIES_PER_CYCLE
