"""One compliance scan per carrier at a time; repeat requests coalesce."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import IntegrityError

from src.workers.tasks import driver_post_save as mod
from src.workers.tasks.driver_post_save import run_compliance_scan

LOCK = "compliance_scan:lock:7"
RERUN = "compliance_scan:rerun:7"


class FakeRedis:
    def __init__(self):
        self.data: dict[str, str] = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.data:
            return None
        self.data[key] = value
        return True

    def eval(self, _script, _n, key, token):
        if self.data.get(key) == token:
            del self.data[key]
            return 1
        return 0

    def delete(self, key):
        return 1 if self.data.pop(key, None) is not None else 0

    def incr(self, key):
        self.data[key] = str(int(self.data.get(key, "0")) + 1)
        return int(self.data[key])

    def expire(self, key, _seconds):
        return 1 if key in self.data else 0


class Harness:
    def __init__(self, redis, scan_effect=None):
        self.redis = redis
        self.scans = 0
        self.lock_during_scan = None
        self.effect = scan_effect

    def run_async(self, coro):
        coro.close()
        self.scans += 1
        if self.redis is not None:
            self.lock_during_scan = LOCK in self.redis.data
        if self.effect:
            self.effect()


@pytest.fixture
def apply_async():
    with patch.object(run_compliance_scan, "apply_async") as m:
        yield m


def _run(harness, redis):
    with (
        patch.object(mod, "_scan_redis", return_value=redis),
        patch.object(mod, "run_async", harness.run_async),
    ):
        run_compliance_scan(7)


def test_lock_free_runs_scan_and_releases_lock(apply_async):
    r = FakeRedis()
    h = Harness(r)
    _run(h, r)
    assert h.scans == 1
    assert h.lock_during_scan is True
    assert LOCK not in r.data
    apply_async.assert_not_called()


def test_lock_held_coalesces_without_running_or_raising(apply_async):
    r = FakeRedis()
    r.data[LOCK] = "someone-else"
    h = Harness(r)
    _run(h, r)
    assert h.scans == 0
    assert RERUN in r.data
    assert r.data[LOCK] == "someone-else"
    apply_async.assert_not_called()


def test_rerun_flag_set_during_run_enqueues_exactly_one_followup(apply_async):
    r = FakeRedis()
    h = Harness(r)

    def burst():
        # Three triggers land while the scan runs.
        for _ in range(3):
            with patch.object(mod, "_scan_redis", return_value=r):
                run_compliance_scan(7)

    h.effect = burst
    _run(h, r)
    assert h.scans == 1
    assert RERUN not in r.data
    assert LOCK not in r.data
    apply_async.assert_called_once_with(args=[7], countdown=5)


def test_integrity_error_sets_rerun_and_does_not_raise(apply_async):
    r = FakeRedis()

    def boom():
        raise IntegrityError("insert", {}, Exception("ix_alerts_dedup"))

    h = Harness(r, scan_effect=boom)
    _run(h, r)
    assert LOCK not in r.data
    assert RERUN not in r.data  # consumed by the follow-up
    apply_async.assert_called_once_with(args=[7], countdown=5)


def test_repeating_integrity_conflict_stops_asking_for_reruns(apply_async):
    """A conflict that recurs on every scan must not rescan forever."""
    r = FakeRedis()

    def boom():
        raise IntegrityError("insert", {}, Exception("ix_alerts_dedup"))

    for _ in range(mod.SCAN_MAX_CONFLICT_RERUNS + 2):
        _run(Harness(r, scan_effect=boom), r)
    assert apply_async.call_count == mod.SCAN_MAX_CONFLICT_RERUNS
    assert LOCK not in r.data
    assert RERUN not in r.data


def test_other_errors_still_propagate_for_autoretry(apply_async):
    r = FakeRedis()

    def boom():
        raise RuntimeError("transient")

    h = Harness(r, scan_effect=boom)
    with pytest.raises(RuntimeError):
        _run(h, r)
    assert LOCK not in r.data


def test_lock_not_released_if_token_no_longer_ours(apply_async):
    r = FakeRedis()
    h = Harness(r, scan_effect=lambda: r.data.__setitem__(LOCK, "other"))
    _run(h, r)
    assert r.data[LOCK] == "other"


def test_redis_down_still_runs_scan(apply_async):
    h = Harness(None)
    _run(h, None)
    assert h.scans == 1

    broken = MagicMock()
    broken.set.side_effect = ConnectionError("down")
    h2 = Harness(None)
    _run(h2, broken)
    assert h2.scans == 1


class TestCoreDiagnosticFilter:
    def _record(self, msg):
        return logging.LogRecord("x", logging.INFO, __file__, 1, msg, None, None)

    def test_drops_only_the_mismatch_event(self):
        from src.utils.logging import DropEventFilter

        f = DropEventFilter({"missing_doc_type_mismatch"})
        assert not f.filter(self._record({"event": "missing_doc_type_mismatch"}))
        assert not f.filter(self._record("missing_doc_type_mismatch driver=x"))
        assert f.filter(self._record({"event": "compliance_scan_complete"}))
        assert f.filter(self._record("compliance_scan_complete"))

    def test_installed_on_core_logger_by_setup(self):
        from src.utils.logging import silence_core_diagnostics

        silence_core_diagnostics()
        silence_core_diagnostics()
        lg = logging.getLogger("fleetmule_core.services.compliance_service")
        from src.utils.logging import DropEventFilter

        assert sum(isinstance(f, DropEventFilter) for f in lg.filters) == 1
        assert not lg.filter(self._record({"event": "missing_doc_type_mismatch"}))
        assert lg.filter(self._record({"event": "compliance_scan_complete"}))
