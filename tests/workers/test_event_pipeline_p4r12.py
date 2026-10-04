"""P4R-12: cooldown per unit of work, a cap that never drops silently, and a
savepoint around each event the relay dispatches.

asyncio_mode = "auto" - bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

pytest.importorskip(
    "fleetmule_core.services.screening_order_failure",
    reason="fleetmule-core pin predates P4R-12",
)

from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.services.agent_trigger_catalog import (
    ensure_default_agent_triggers,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.event_trigger_dispatch import SKIPPED_PREFIX, dispatch_event
from src.workers.tasks import domain_event_relay
from src.workers.tasks.event_handlers import EVENT_HANDLERS
from tests.workers.test_event_trigger_dispatch import (
    GATE_ON,
    _carrier,
    _event,
    _trigger,
)


class FakeRedis:
    """``SET NX EX`` and ``GET`` over a dict: what the cooldown actually uses."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def set(self, key, value, nx=False, ex=None):
        if nx and key in self.data:
            return None
        self.data[key] = value
        return True

    async def get(self, key):
        value = self.data.get(key)
        return value.encode() if value is not None else None

    async def delete(self, key):
        self.data.pop(key, None)

    async def eval(self, script, numkeys, *keys_and_args):
        """The compare-and-delete script, evaluated natively (no Lua here)."""
        assert "redis.call('del'" in script and numkeys == 1
        key, expected = keys_and_args
        if self.data.get(key) == expected:
            del self.data[key]
            return 1
        return 0

    async def aclose(self):
        pass


class NoEvalRedis(FakeRedis):
    """A client without ``eval``: exercises the non-atomic fallback."""

    def __getattribute__(self, name):
        if name == "eval":
            raise AttributeError(name)
        return super().__getattribute__(name)


class EvalOnlyRedis(FakeRedis):
    """GET/DELETE are forbidden: release must go through the one script."""

    async def delete(self, key):
        raise AssertionError("release used a plain DELETE")


async def _runs(db: AsyncSession, task: ScheduledTask) -> list[ScheduledTaskRun]:
    return list(
        (
            await db.exec(
                select(ScheduledTaskRun)
                .where(ScheduledTaskRun.scheduled_task_id == task.id)
                .order_by(ScheduledTaskRun.id)
            )
        ).all()
    )


class TestDeterministicTriggersAreNotCooledDown:
    async def test_two_blocked_steps_of_one_candidate_each_get_a_run(
        self, db: AsyncSession
    ):
        """One readiness sync routinely blocks two steps; both need a task."""
        carrier = await _carrier(db, settings=GATE_ON)
        await ensure_default_agent_triggers(
            db, carrier.id, available_handlers=frozenset(EVENT_HANDLERS)
        )
        redis = FakeRedis()
        out = []
        for step in ("mvr", "psp"):
            event = await _event(
                db,
                carrier,
                event_type="hiring_step_blocked",
                source="readiness",
                entity_id=9,
                payload={"step_id": step, "reason_code": "not_ordered"},
            )
            out += await dispatch_event(
                db, event, redis=redis, carrier_settings=carrier.settings
            )
        assert [d.handler for d in out] == ["hiring_step_blocked_post"] * 2
        assert redis.data == {}, "a deterministic catalog trigger took a cooldown"

    async def test_a_deterministic_row_that_never_set_a_cooldown_has_none(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier)
        # A hand-written row naming no cooldown at all: the schema default
        # (600s) is not a choice anybody made.
        task.config = {
            "event_types": ["mvr_completed"],
            "handler": "readiness_recompute",
        }
        db.add(task)
        await db.flush()
        redis = FakeRedis()
        redis.data[f"event_agent:{task.id}:driver:42"] = "1"

        event = await _event(db, carrier)
        out = await dispatch_event(
            db, event, redis=redis, carrier_settings=carrier.settings
        )
        assert len(out) == 1

    async def test_an_explicit_deterministic_cooldown_still_applies(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await _trigger(db, carrier, cooldown_seconds=600)
        redis = FakeRedis()
        first = await dispatch_event(
            db,
            await _event(db, carrier),
            redis=redis,
            carrier_settings=carrier.settings,
        )
        second = await dispatch_event(
            db,
            await _event(db, carrier),
            redis=redis,
            carrier_settings=carrier.settings,
        )
        assert len(first) == 1 and second == []


class TestLlmCoalescing:
    async def _llm(self, db, carrier, **kw):
        return await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            cooldown_seconds=600,
            **kw,
        )

    async def test_a_burst_is_one_run_plus_rows_pointing_at_it(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await self._llm(db, carrier)
        redis = FakeRedis()
        results = []
        for _ in range(3):
            results.append(
                await dispatch_event(
                    db,
                    await _event(db, carrier),
                    redis=redis,
                    carrier_settings=carrier.settings,
                )
            )
        assert [len(r) for r in results] == [1, 0, 0]

        first, *rest = await _runs(db, task)
        assert len(rest) == 2
        for run in rest:
            assert run.error_message.startswith(SKIPPED_PREFIX)
            assert run.output_data["coalesced_into_run_id"] == first.id

    async def test_scope_by_payload_key_gives_each_value_its_own_window(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await self._llm(db, carrier, cooldown_scope="entity+payload_key:step_id")
        redis = FakeRedis()

        async def fire(step):
            return await dispatch_event(
                db,
                await _event(db, carrier, payload={"step_id": step}),
                redis=redis,
                carrier_settings=carrier.settings,
            )

        assert len(await fire("mvr")) == 1
        assert len(await fire("psp")) == 1
        assert await fire("mvr") == []


class TestDailyCap:
    async def test_an_llm_event_over_the_cap_gets_a_closed_run_not_nothing(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        task = await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            cooldown_seconds=0,
            max_runs_per_day=2,
        )
        events = [await _event(db, carrier, entity_id=i) for i in range(1, 5)]
        out = [
            await dispatch_event(db, e, redis=None, carrier_settings=carrier.settings)
            for e in events
        ]
        assert [len(o) for o in out] == [1, 1, 0, 0]

        runs = await _runs(db, task)
        assert len(runs) == 4
        capped = runs[2:]
        assert {r.error_message for r in capped} == {
            f"{SKIPPED_PREFIX} daily cap (2/day) reached"
        }
        assert {r.trigger_event_id for r in capped} == {e.id for e in events[2:]}

        # A redelivery of a capped event is still a no-op, and the closed rows
        # did not ratchet the count.
        again = await dispatch_event(
            db, events[2], redis=None, carrier_settings=carrier.settings
        )
        assert again == []
        assert len(await _runs(db, task)) == 4

    async def test_deterministic_triggers_are_exempt(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, cooldown_seconds=0, max_runs_per_day=1)
        for i in range(1, 4):
            out = await dispatch_event(
                db,
                await _event(db, carrier, entity_id=i),
                redis=None,
                carrier_settings=carrier.settings,
            )
            assert len(out) == 1
        assert all(r.error_message is None for r in await _runs(db, task))

    async def test_cooldown_closed_rows_do_not_count_toward_the_cap(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        task = await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            cooldown_seconds=600,
            max_runs_per_day=2,
        )
        redis = FakeRedis()
        # Five events about one entity: one run, four coalesced rows.
        for _ in range(5):
            await dispatch_event(
                db,
                await _event(db, carrier),
                redis=redis,
                carrier_settings=carrier.settings,
            )
        # Another entity still has budget: the cap saw one run, not five rows.
        out = await dispatch_event(
            db,
            await _event(db, carrier, entity_id=99),
            redis=redis,
            carrier_settings=carrier.settings,
        )
        assert len(out) == 1
        assert len(await _runs(db, task)) == 6


class TestRelayIsolatesEachEvent:
    async def test_a_failure_after_the_runs_were_made_leaves_no_orphan(
        self, db: AsyncSession
    ):
        """Two triggers match one event; sending fails on the second.

        Before the savepoint the first trigger's ``pending`` run (and the
        second's) were flushed into the pass's transaction and then committed
        for the retry bookkeeping: runs with no message behind them.
        """
        carrier = await _carrier(db)
        a = await _trigger(db, carrier, cooldown_seconds=0)
        b = await _trigger(db, carrier, cooldown_seconds=0)
        event = await _event(db, carrier)

        calls = {"n": 0}

        def flaky_send(dispatch):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("broker down")
            return "execute_event_handler"

        with (
            patch.object(domain_event_relay, "_send", side_effect=flaky_send),
            patch.object(domain_event_relay, "_dispatch_redis", return_value=None),
        ):
            await domain_event_relay.relay_once(db)

        assert await _runs(db, a) == []
        assert await _runs(db, b) == []
        await db.refresh(event)
        assert event.attempts == 1
        assert event.published_at is None
        assert "broker down" in event.last_error

    async def test_a_good_event_beside_a_failing_one_keeps_its_runs(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, cooldown_seconds=0)
        bad = await _event(db, carrier, entity_id=1)
        good = await _event(db, carrier, entity_id=2)

        def send(dispatch):
            if dispatch.event_id == bad.id:
                raise RuntimeError("nope")
            return "execute_event_handler"

        with (
            patch.object(domain_event_relay, "_send", side_effect=send),
            patch.object(domain_event_relay, "_dispatch_redis", return_value=None),
        ):
            await domain_event_relay.relay_once(db)

        runs = await _runs(db, task)
        assert [r.trigger_event_id for r in runs] == [good.id]
        await db.refresh(good)
        assert good.published_at is not None
        assert task.status == ScheduledTaskStatus.active
        assert task.task_type == ScheduledTaskType.event_agent


class TestRetention:
    async def _event(self, db, carrier, **kw):
        from fleetmule_core.models.domain_event import DomainEvent

        event = DomainEvent(
            client_id=carrier.id,
            event_type="mvr_completed",
            source="notify",
            entity_type="driver",
            entity_id=1,
            **kw,
        )
        db.add(event)
        await db.flush()
        return event

    async def _ids(self, db, model):
        return set((await db.exec(select(model.id))).all())

    async def test_it_deletes_only_what_is_old_and_terminal(self, db: AsyncSession):
        from datetime import UTC, datetime, timedelta

        from fleetmule_core.models.domain_event import DomainEvent

        now = datetime.now(UTC)
        carrier = await _carrier(db)
        old_pub = await self._event(db, carrier, published_at=now - timedelta(days=91))
        new_pub = await self._event(db, carrier, published_at=now - timedelta(days=89))
        # Dead letters live 180 days, not 90.
        old_dead = await self._event(db, carrier, failed_at=now - timedelta(days=181))
        mid_dead = await self._event(db, carrier, failed_at=now - timedelta(days=100))
        # A pending event is never pruned, however old (it is still owed).
        pending = await self._event(db, carrier)
        pending.created_at = now - timedelta(days=400)
        db.add(pending)
        await db.flush()

        counts = await domain_event_relay.prune_once(db, now=now)

        assert counts["domain_events_published"] == 1
        assert counts["domain_events_dead_lettered"] == 1
        assert await self._ids(db, DomainEvent) == {
            new_pub.id,
            mid_dead.id,
            pending.id,
        }
        assert old_pub.id not in await self._ids(db, DomainEvent)
        assert old_dead.id not in await self._ids(db, DomainEvent)

    async def test_event_runs_follow_their_own_window_and_status(
        self, db: AsyncSession
    ):
        from datetime import UTC, datetime, timedelta

        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            TriggeredBy,
        )

        now = datetime.now(UTC)
        carrier = await _carrier(db)
        task = await _trigger(db, carrier)

        async def run(status, age_days, triggered_by=TriggeredBy.event):
            r = ScheduledTaskRun(
                scheduled_task_id=task.id,
                client_id=carrier.id,
                status=status,
                triggered_by=triggered_by,
            )
            db.add(r)
            await db.flush()
            r.created_at = now - timedelta(days=age_days)
            db.add(r)
            await db.flush()
            return r

        old_ok = await run(RunStatus.success, 100)
        old_failed = await run(RunStatus.failed, 100)
        recent = await run(RunStatus.success, 10)
        stuck_pending = await run(RunStatus.pending, 100)
        stuck_running = await run(RunStatus.running, 100)
        scheduled_old = await run(RunStatus.success, 100, TriggeredBy.scheduler)

        counts = await domain_event_relay.prune_once(db, now=now)

        assert counts["event_runs"] == 2
        left = await self._ids(db, ScheduledTaskRun)
        assert left == {
            recent.id,
            stuck_pending.id,
            stuck_running.id,
            scheduled_old.id,
        }
        assert old_ok.id not in left and old_failed.id not in left

    async def test_it_drains_a_backlog_in_batches(self, db: AsyncSession):
        from datetime import UTC, datetime, timedelta

        from fleetmule_core.models.domain_event import DomainEvent

        now = datetime.now(UTC)
        carrier = await _carrier(db)
        for _ in range(5):
            await self._event(db, carrier, published_at=now - timedelta(days=200))
        with patch.object(domain_event_relay, "PRUNE_BATCH_SIZE", 2):
            counts = await domain_event_relay.prune_once(db, now=now)
        assert counts["domain_events_published"] == 5
        assert await self._ids(db, DomainEvent) == set()

    def test_the_beat_entry_is_a_daily_crontab_on_the_default_queue(self):
        from celery.schedules import crontab

        from src.workers.celery_app import app

        entry = app.conf.beat_schedule["prune-domain-events"]
        assert entry["task"] == (
            "src.workers.tasks.domain_event_relay.prune_domain_events"
        )
        assert isinstance(entry["schedule"], crontab)

    def test_the_windows_are_settings(self):
        from src.settings.settings import get_settings

        s = get_settings()
        assert s.DOMAIN_EVENT_RETENTION_DAYS == 90
        assert s.DOMAIN_EVENT_DEAD_LETTER_RETENTION_DAYS == 180
        assert s.EVENT_RUN_RETENTION_DAYS == 90


class TestRolledBackEventDoesNotLeakItsCooldown:
    """A savepoint rollback must not leave the cooldown key behind."""

    async def _two_llm(self, db, carrier):
        a = await _trigger(db, carrier, mode="llm", handler=None, cooldown_seconds=600)
        b = await _trigger(db, carrier, mode="llm", handler=None, cooldown_seconds=600)
        return a, b

    async def _fail_once_then_ok(self, db, redis):
        calls = {"n": 0}

        def flaky_send(dispatch):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("broker down")
            return "execute_event_agent"

        with (
            patch.object(domain_event_relay, "_send", side_effect=flaky_send),
            patch.object(domain_event_relay, "_dispatch_redis", return_value=redis),
        ):
            await domain_event_relay.relay_once(db)
        return calls

    async def test_send_failure_releases_keys_and_retry_creates_runs(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        a, b = await self._two_llm(db, carrier)
        event = await _event(db, carrier)
        redis = FakeRedis()

        await self._fail_once_then_ok(db, redis)
        assert redis.data == {}, "rolled-back runs left their cooldown held"
        assert await _runs(db, a) == [] and await _runs(db, b) == []

        # The retry, a pass later: runs are created, not coalesced.
        await db.refresh(event)
        event.last_attempt_at = datetime.now(UTC) - timedelta(minutes=10)
        db.add(event)
        await db.flush()
        with (
            patch.object(
                domain_event_relay, "_send", return_value="execute_event_agent"
            ),
            patch.object(domain_event_relay, "_dispatch_redis", return_value=redis),
        ):
            await domain_event_relay.relay_once(db)
        runs = await _runs(db, a)
        assert len(runs) == 1
        assert runs[0].status is RunStatus.pending
        assert not (runs[0].output_data or {}).get("coalesced_into_run_id")
        await db.refresh(event)
        assert event.published_at is not None

    async def test_dispatch_raising_midway_releases_keys(self, db: AsyncSession):
        carrier = await _carrier(db)
        a, _b = await self._two_llm(db, carrier)
        event = await _event(db, carrier)
        redis = FakeRedis()

        real = dispatch_event.__globals__["_create_run"]
        calls = {"n": 0}

        async def boom(db_, *, task, event):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("db hiccup")
            return await real(db_, task=task, event=event)

        with patch("src.services.event_trigger_dispatch._create_run", boom):
            with pytest.raises(RuntimeError):
                await dispatch_event(
                    db, event, redis=redis, carrier_settings=carrier.settings
                )
        assert redis.data == {}

    async def test_a_stale_holder_for_a_missing_run_is_not_held(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(
            db, carrier, mode="llm", handler=None, cooldown_seconds=600
        )
        event = await _event(db, carrier)
        redis = FakeRedis()
        # A key left by a run that no longer exists.
        redis.data[f"event_agent:{task.id}:driver:42"] = "987654"

        out = await dispatch_event(
            db, event, redis=redis, carrier_settings=carrier.settings
        )
        assert len(out) == 1
        runs = await _runs(db, task)
        assert len(runs) == 1 and runs[0].status is RunStatus.pending
        assert redis.data[f"event_agent:{task.id}:driver:42"] == str(runs[0].id)

    async def test_a_live_holder_still_coalesces(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(
            db, carrier, mode="llm", handler=None, cooldown_seconds=600
        )
        redis = FakeRedis()
        first = await dispatch_event(
            db,
            await _event(db, carrier),
            redis=redis,
            carrier_settings=carrier.settings,
        )
        second = await dispatch_event(
            db,
            await _event(db, carrier),
            redis=redis,
            carrier_settings=carrier.settings,
        )
        assert len(first) == 1 and second == []
        runs = await _runs(db, task)
        assert runs[1].output_data["coalesced_into_run_id"] == runs[0].id

    async def test_release_never_deletes_another_runs_key(self):
        from src.services.event_trigger_dispatch import release_cooldowns

        redis = FakeRedis()
        redis.data["k"] = "7"
        await release_cooldowns(redis, [("k", 5)])
        assert redis.data == {"k": "7"}
        await release_cooldowns(redis, [("k", 7)])
        assert redis.data == {}

    async def test_agent_runner_tolerates_a_rolled_back_run(self, db: AsyncSession):
        """A message published before the rollback finds no run: not visible."""
        from src.workers.tasks import event_agent_runner
        from tests.workers.test_event_runners import _db_ctx

        carrier = await _carrier(db)
        task = await _trigger(db, carrier, mode="llm", handler=None)
        event = await _event(db, carrier)
        with patch.object(event_agent_runner, "get_async_db", _db_ctx(db)):
            assert (
                await event_agent_runner._execute(task.id, 9_999_999, event.id) is False
            )


class TestDailyCapLoggedOncePerTriggerDay:
    async def test_warning_emitted_once_not_per_event(self, db: AsyncSession):
        carrier = await _carrier(db)
        await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            cooldown_seconds=0,
            max_runs_per_day=1,
            catalog_key="cap_probe",
        )
        with patch("src.services.event_trigger_dispatch.logger") as log:
            for i in range(4):
                await dispatch_event(
                    db,
                    await _event(db, carrier, entity_id=i),
                    redis=None,
                    carrier_settings=carrier.settings,
                )
        warns = [
            c
            for c in log.warning.call_args_list
            if c.args and c.args[0] == "event_trigger_daily_cap_reached"
        ]
        assert len(warns) == 1
        kw = warns[0].kwargs
        assert kw["carrier_id"] == carrier.id
        assert kw["trigger_key"] == "cap_probe"
        assert kw["count"] == 1 and kw["cap"] == 1


class TestCooldownReleaseIsAtomic:
    async def test_release_goes_through_the_compare_and_delete_script(self):
        from src.services.event_trigger_dispatch import release_cooldowns

        redis = EvalOnlyRedis()
        redis.data["k"] = "5"
        await release_cooldowns(redis, [("k", 5)])
        assert redis.data == {}

    async def test_release_leaves_a_changed_holder_alone(self):
        from src.services.event_trigger_dispatch import release_cooldowns

        redis = EvalOnlyRedis()
        redis.data["k"] = "9"
        await release_cooldowns(redis, [("k", 5)])
        assert redis.data == {"k": "9"}

    async def test_fallback_without_eval_still_compares_the_holder(self):
        from src.services.event_trigger_dispatch import release_cooldowns

        redis = NoEvalRedis()
        redis.data["k"] = "7"
        await release_cooldowns(redis, [("k", 5)])
        assert redis.data == {"k": "7"}
        await release_cooldowns(redis, [("k", 7)])
        assert redis.data == {}

    async def test_a_redis_error_during_release_is_swallowed(self):
        from unittest.mock import AsyncMock

        from src.services.event_trigger_dispatch import release_cooldowns

        redis = AsyncMock()
        redis.eval.side_effect = ConnectionError("down")
        await release_cooldowns(redis, [("k", 5)])  # must not raise

    async def test_takeover_deletes_only_the_stale_holder_it_read(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        task = await _trigger(
            db, carrier, mode="llm", handler=None, cooldown_seconds=600
        )
        event = await _event(db, carrier)
        key = f"event_agent:{task.id}:driver:42"
        redis = EvalOnlyRedis()
        redis.data[key] = "987654"  # stale: no such run
        real_eval = redis.eval

        async def racing_eval(script, numkeys, k, expected):
            # Another worker takes the window between our read and our delete.
            redis.data[k] = "555555"
            return await real_eval(script, numkeys, k, expected)

        redis.eval = racing_eval
        out = await dispatch_event(
            db, event, redis=redis, carrier_settings=carrier.settings
        )
        assert out == [], "took over a window another run had just claimed"
        assert redis.data[key] == "555555"
        runs = await _runs(db, task)
        assert runs[0].output_data["coalesced_into_run_id"] == 555555

    async def test_takeover_works_without_eval(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(
            db, carrier, mode="llm", handler=None, cooldown_seconds=600
        )
        event = await _event(db, carrier)
        redis = NoEvalRedis()
        redis.data[f"event_agent:{task.id}:driver:42"] = "987654"
        out = await dispatch_event(
            db, event, redis=redis, carrier_settings=carrier.settings
        )
        assert len(out) == 1
