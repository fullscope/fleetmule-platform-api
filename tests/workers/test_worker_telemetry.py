"""PAI-B6: Logfire bootstrap, Celery signal wiring and flush on exit.

No test here may export: tokens are absent, or ``configure_observability`` /
``logfire`` are replaced by recorders, or spans go to an in-memory exporter.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

import src.telemetry as telemetry
from src.workers import celery_app

_REAL_INSTRUMENT_CELERY = telemetry._instrument_celery


def _settings(
    *,
    enabled: bool = True,
    token: str | None = None,
    include_content: bool = True,
    agents_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        LOGFIRE_ENABLED=enabled,
        LOGFIRE_TOKEN=SecretStr(token) if token else None,
        LOGFIRE_INCLUDE_CONTENT=include_content,
        ENV="staging",
        AGENTS_CONFIG=agents_config,
    )


@pytest.fixture(autouse=True)
def _isolated_telemetry():
    telemetry._reset_for_tests()
    yield
    telemetry._reset_for_tests()


@pytest.fixture
def recorder(monkeypatch):
    """Replace the SDK touch points with recorders; return the call log."""
    import logfire
    from fleetmule_agents.core import observability

    # init_worker_logging also re-applies logging, which reads real settings.
    monkeypatch.setattr("src.utils.logging.setup_global_logging", lambda: None)

    calls: dict[str, list] = {"configured": [], "celery": [], "flush": []}
    monkeypatch.setattr(
        observability,
        "configure_observability",
        lambda config: calls["configured"].append(config),
    )
    # Independent of the logfire[celery] extra, which the lock does not carry:
    # patch our wrapper (the guard itself is tested separately below).
    monkeypatch.setattr(
        telemetry, "_instrument_celery", lambda: calls["celery"].append(1) or True
    )
    monkeypatch.setattr(
        logfire,
        "force_flush",
        lambda timeout_millis=3000: calls["flush"].append(timeout_millis),
    )

    def use(**kw):
        stub = _settings(**kw)
        monkeypatch.setattr("src.settings.get_settings", lambda: stub)
        return stub

    calls["use"] = use  # type: ignore[assignment]
    return calls


class TestInitTelemetry:
    def test_disabled_configures_and_instruments_nothing(self, recorder):
        recorder["use"](enabled=False)

        assert telemetry.init_telemetry("fm-worker") is False
        assert recorder["configured"] == []
        assert recorder["celery"] == []

    def test_enabled_applies_same_fields_agents_uses(self, recorder):
        recorder["use"](token="tok", include_content=False)

        assert telemetry.init_telemetry("fm-worker") is True

        (config,) = recorder["configured"]
        assert config.logfire_enabled is True
        assert config.logfire_token == "tok"
        assert config.logfire_service_name == "fm-worker"
        assert config.logfire_environment == "staging"
        # Redaction toggle is carried through untouched.
        assert config.logfire_include_content is False
        assert len(recorder["celery"]) == 1

    def test_agents_config_json_wins_like_configure_agents(self, recorder):
        recorder["use"](
            agents_config={"logfire_include_content": False, "google_api_key": "x"}
        )

        telemetry.init_telemetry("fm-api")

        (config,) = recorder["configured"]
        assert config.logfire_include_content is False

    def test_celery_is_instrumented_once_per_process(self, recorder):
        recorder["use"]()

        telemetry.init_telemetry("fm-worker")
        telemetry.init_telemetry("fm-worker")

        assert len(recorder["celery"]) == 1

    def test_failure_is_swallowed(self, recorder, monkeypatch):
        recorder["use"]()

        def boom():
            raise RuntimeError("instrumentation exploded")

        monkeypatch.setattr(telemetry, "_instrument_celery", boom)

        # Telemetry must never take down a worker or the API.
        assert telemetry.init_telemetry("fm-worker") is False

    def test_agents_setup_defaults_match_process_service_name(self, recorder):
        stub = recorder["use"](token="tok")
        telemetry.init_telemetry("fm-worker")

        defaults = telemetry.logfire_defaults(stub)

        (applied,) = recorder["configured"]
        assert defaults["logfire_service_name"] == applied.logfire_service_name
        assert defaults["logfire_token"] == applied.logfire_token

    @pytest.mark.parametrize(
        ("service", "expected"),
        [("fm-api", ("path",)), ("fm-worker", ())],
    )
    def test_only_the_api_exempts_the_request_path_from_scrubbing(
        self, recorder, service, expected
    ):
        """ENG-1034: the exemption sits in the shared defaults, so the
        process bootstrap and configure_agents() build the same config."""
        stub = recorder["use"]()
        telemetry.init_telemetry(service)

        defaults = telemetry.logfire_defaults(stub)

        assert defaults["logfire_unscrubbed_attributes"] == expected


class TestInstrumentationExtraGuard:
    def test_missing_extra_logs_once_and_keeps_everything_else(
        self, recorder, monkeypatch
    ):
        import importlib.util

        import logfire

        recorder["use"]()
        # Restore the real guard (the fixture stubbed it) and report the extra
        # as absent; instrument_celery must then not be reached at all.
        monkeypatch.setattr(telemetry, "_instrument_celery", _REAL_INSTRUMENT_CELERY)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        reached = []
        monkeypatch.setattr(
            logfire, "instrument_celery", lambda **kw: reached.append(1)
        )

        # structlog loggers are cached on first use, so capture_logs() can miss
        # a module-level logger; swap in a recorder instead.
        logs: list[dict] = []

        class _Recorder:
            def warning(self, event, **kw):
                logs.append({"event": event, **kw})

            def debug(self, *a, **kw): ...

        monkeypatch.setattr(telemetry, "logger", _Recorder())
        assert telemetry.init_telemetry("fm-worker") is True
        assert telemetry.init_telemetry("fm-worker") is True

        assert reached == []
        assert [
            log["event"]
            for log in logs
            if log["event"] == "celery_instrumentation_unavailable"
        ] == ["celery_instrumentation_unavailable"]
        assert len(recorder["configured"]) == 2  # agents dedupes by fingerprint
        # Flush still works: the exporter is up, only task spans are missing.
        telemetry.flush_telemetry()
        assert recorder["flush"] == [3000]


class TestFlush:
    def test_flush_before_init_is_a_noop(self, recorder):
        # A forked child inherits the parent, which never initialises telemetry.
        telemetry.flush_telemetry()
        assert recorder["flush"] == []

    def test_flush_after_init_forces_flush(self, recorder):
        recorder["use"]()
        telemetry.init_telemetry("fm-worker")

        telemetry.flush_telemetry(timeout_millis=1234)

        assert recorder["flush"] == [1234]

    def test_flush_failure_is_swallowed(self, recorder, monkeypatch):
        import logfire

        recorder["use"]()
        telemetry.init_telemetry("fm-worker")
        monkeypatch.setattr(
            logfire,
            "force_flush",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("down")),
        )

        telemetry.flush_telemetry()


class TestCelerySignals:
    def test_worker_process_init_configures_this_child(self, recorder):
        recorder["use"]()

        celery_app.init_worker_logging()

        (config,) = recorder["configured"]
        assert config.logfire_service_name == "fm-worker"
        assert len(recorder["celery"]) == 1

    def test_there_is_one_worker_process_init_logging_handler(self):
        from celery.signals import worker_process_init

        names = [
            getattr(ref(), "__name__", "")
            for _id, ref, *_ in worker_process_init.receivers
        ]
        # Telemetry rides inside init_worker_logging, not a second handler.
        assert "init_worker_telemetry" not in names
        assert names.count("init_worker_logging") == 1

    def test_nothing_runs_at_import_in_the_parent(self, recorder):
        # Re-importing/using the module must not initialise anything: only the
        # signal handlers do, and they run per child.
        assert recorder["configured"] == []
        assert telemetry._applied is False

    def test_shutdown_signals_flush(self, recorder):
        recorder["use"]()
        celery_app.init_worker_logging()

        celery_app.flush_worker_telemetry()
        celery_app.flush_worker_telemetry_on_shutdown()
        celery_app.flush_telemetry_on_task_failure()

        assert recorder["flush"] == [3000, 3000, 2000]

    def test_signals_are_connected(self):
        from celery.signals import (
            beat_init,
            task_failure,
            worker_process_init,
            worker_process_shutdown,
            worker_shutdown,
        )

        def connected(signal, fn):
            return any(ref() is fn for _id, ref, *_ in signal.receivers)

        assert connected(worker_process_init, celery_app.init_worker_logging)
        assert connected(worker_process_shutdown, celery_app.flush_worker_telemetry)
        assert connected(worker_shutdown, celery_app.flush_worker_telemetry_on_shutdown)
        assert connected(task_failure, celery_app.flush_telemetry_on_task_failure)
        assert connected(beat_init, celery_app.init_beat_telemetry)

    def test_beat_uses_its_own_service_name(self, recorder):
        recorder["use"]()

        celery_app.init_beat_telemetry()

        (config,) = recorder["configured"]
        assert config.logfire_service_name == "fm-beat"


class TestWorkerServiceName:
    @staticmethod
    def _app(queues):
        return SimpleNamespace(
            amqp=SimpleNamespace(
                queues=SimpleNamespace(consume_from={q: object() for q in queues})
            )
        )

    def test_browser_only_queues_name_the_browser_worker(self):
        app = self._app(["clearinghouse", "permits"])
        assert telemetry.worker_service_name(app) == "fm-browser-worker"

    def test_default_queue_is_the_plain_worker(self):
        assert telemetry.worker_service_name(self._app(["celery"])) == "fm-worker"

    def test_mixed_queues_are_the_plain_worker(self):
        app = self._app(["celery", "permits"])
        assert telemetry.worker_service_name(app) == "fm-worker"

    def test_unreadable_app_falls_back(self):
        assert telemetry.worker_service_name(object()) == "fm-worker"


class TestRealSdkNeverExports:
    """Drive the real agents wiring: enabled without a token must not export."""

    @pytest.fixture
    def real_sdk(self):
        import logfire
        from fleetmule_agents.core import observability
        from pydantic_ai import Agent

        observability._reset_for_tests()
        yield logfire
        observability._reset_for_tests()
        Agent.instrument_all(False)
        logfire.configure(send_to_logfire=False, console=False)

    def test_enabled_without_token_has_no_network_exporter(self, real_sdk, monkeypatch):
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        stub = _settings(enabled=True, token=None)
        monkeypatch.setattr("src.settings.get_settings", lambda: stub)

        assert telemetry.init_telemetry("fm-worker", instrument_celery=False)

        provider = real_sdk.DEFAULT_LOGFIRE_INSTANCE.config.get_tracer_provider()
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with real_sdk.span("relay pass"):
            pass
        telemetry.flush_telemetry()

        assert [s.name for s in exporter.get_finished_spans()] == ["relay pass"]
        resource = exporter.get_finished_spans()[0].resource.attributes
        assert resource["service.name"] == "fm-worker"
        assert resource["deployment.environment.name"] == "staging"
        # No Logfire/OTLP exporter was installed anywhere in the provider.
        names = {
            type(getattr(p, "span_exporter", p)).__name__ for p in _processors(provider)
        }
        assert not any("OTLP" in n or "Logfire" in n for n in names), names


def _processors(provider) -> list:
    inner = getattr(provider, "provider", provider)
    multi = getattr(inner, "_active_span_processor", None)
    procs = list(getattr(multi, "_span_processors", ()))
    flat = []
    for p in procs:
        flat.append(p)
        flat.extend(getattr(p, "processors", ()) or ())
    return flat


class TestCeleryInstrumentationAttributes:
    def test_task_spans_do_not_carry_args_or_kwargs(self):
        pytest.importorskip("opentelemetry.instrumentation.celery")
        from opentelemetry.instrumentation.celery import utils

        assert "args" not in utils.CELERY_CONTEXT_ATTRIBUTES
        assert "kwargs" not in utils.CELERY_CONTEXT_ATTRIBUTES
