"""P4R-14: the agent queue startup guard and the ``none`` allowlist sentinel."""

from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

from src.settings.settings import Settings as ChatSettings
from src.workers import agent_queue_guard as guard


def _app(replies):
    app = MagicMock()
    app.control.inspect.return_value.active_queues.return_value = replies
    return app


def _no_sleep(_s):
    return None


def test_default_queue_never_probes():
    app = _app(None)
    assert guard.check_agent_queue(app, "celery", sleep=_no_sleep) is True
    app.control.inspect.assert_not_called()


def test_consumed_queue_is_quiet():
    app = _app({"w1": [{"name": "agents"}], "w2": [{"name": "celery"}]})
    with capture_logs() as logs:
        assert guard.check_agent_queue(app, "agents", sleep=_no_sleep) is True
    assert not [entry for entry in logs if entry["log_level"] == "error"]


def test_unconsumed_queue_logs_error():
    app = _app({"w2": [{"name": "celery"}]})
    with capture_logs() as logs:
        ok = guard.check_agent_queue(app, "agents", attempts=2, sleep=_no_sleep)
    assert ok is False
    errors = [e for e in logs if e["event"] == "agent_queue_unconsumed"]
    assert len(errors) == 1 and errors[0]["log_level"] == "error"
    assert errors[0]["queue"] == "agents"
    assert app.control.inspect.return_value.active_queues.call_count == 2


def test_no_workers_answering_is_unconsumed():
    with capture_logs() as logs:
        assert guard.check_agent_queue(_app(None), "agents", sleep=_no_sleep) is False
    assert any(e["event"] == "agent_queue_unconsumed" for e in logs)


def test_consumer_appearing_on_retry_passes():
    app = MagicMock()
    app.control.inspect.return_value.active_queues.side_effect = [
        {"w2": [{"name": "celery"}]},
        {"w2": [{"name": "celery"}], "w3": [{"name": "agents"}]},
    ]
    with capture_logs() as logs:
        assert guard.check_agent_queue(app, "agents", sleep=_no_sleep) is True
    assert not any(e["event"] == "agent_queue_unconsumed" for e in logs)


def test_broker_error_never_raises():
    app = MagicMock()
    app.control.inspect.side_effect = ConnectionError("broker down")
    with capture_logs() as logs:
        assert (
            guard.check_agent_queue(app, "agents", attempts=1, sleep=_no_sleep) is False
        )
    assert any(e["event"] == "agent_queue_probe_failed" for e in logs)
    assert any(e["event"] == "agent_queue_unconsumed" for e in logs)


def test_guard_is_registered_on_worker_ready():
    from celery.signals import worker_ready

    import src.workers.celery_app  # noqa: F401

    uids = [lookup[0][0] for lookup in worker_ready.receivers]
    assert "agent-queue-guard" in uids


@pytest.mark.parametrize("raw", ["none", "None", " NONE ", "", "  "])
@pytest.mark.parametrize(
    "field", ["AUTOPILOT_CARRIER_ALLOWLIST", "AUTOPILOT_LIVE_CARRIERS"]
)
def test_none_sentinel_parses_to_empty(monkeypatch, field, raw):
    monkeypatch.setenv(f"APP_{field}", raw)
    assert getattr(ChatSettings(), field) == set()


def test_real_values_still_parse(monkeypatch):
    monkeypatch.setenv("APP_AUTOPILOT_CARRIER_ALLOWLIST", "62, 17")
    monkeypatch.setenv("APP_AUTOPILOT_LIVE_CARRIERS", "[62]")
    s = ChatSettings()
    assert s.AUTOPILOT_CARRIER_ALLOWLIST == {62, 17}
    assert s.AUTOPILOT_LIVE_CARRIERS == {62}


def test_garbage_still_fails_boot(monkeypatch):
    monkeypatch.setenv("APP_AUTOPILOT_CARRIER_ALLOWLIST", "none,62")
    with pytest.raises(Exception):
        ChatSettings()
