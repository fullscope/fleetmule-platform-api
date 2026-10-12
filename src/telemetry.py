"""Process-level Logfire bootstrap for the API, Celery workers and beat (PAI-B6).

Before this module Logfire was configured in exactly one place, lazily, from
``fleetmule_agents.configure()`` -- which the API skips when chat is off or
misconfigured, and which workers only reached inside five agent tasks.  Every
other task emitted no-op spans, agent spans were orphan roots, and buffered
spans died with a recycled or SIGKILLed prefork child.

What this does
--------------
* :func:`init_telemetry` applies the *same* settings ``fleetmule_agents`` uses
  by calling its public ``configure_observability(AgentsConfig)`` -- so
  ``include_content``, ``include_binary_content=False``, the root-logger bridge
  and its provider/credential/sqlalchemy denylist are one code path, not a copy
  that can drift.  Nothing here weakens or re-states that redaction.  The
  ``AgentsConfig`` built for it is used only to carry the ``logfire_*`` fields
  (``google_api_key`` is a required field, filled with a placeholder; this
  config is never passed to ``configure()``).
* It then calls ``logfire.instrument_celery()`` once per process (skipped, with
  one warning, if the ``logfire[celery]`` extra is not installed), so task spans
  parent the agent spans and trace context flows API -> broker -> worker.  The
  OTel Celery instrumentation records task *metadata* (name, id, queue, state,
  retries), not task args/kwargs, so no extra PII enters spans.
* :func:`flush_telemetry` is ``logfire.force_flush`` that never raises, for
  ``worker_process_shutdown`` (max-tasks-per-child recycle), ``worker_shutdown``
  (solo pool) and the task-failure / soft-time-limit path.

No-op guarantees
----------------
Disabled (``APP_LOGFIRE_ENABLED`` false) -> nothing is configured, instrumented
or started.  Enabled without ``APP_LOGFIRE_TOKEN`` -> ``send_to_logfire=
"if-token-present"`` (inside agents' ``configure_observability``) means no
Logfire exporter; only an operator-chosen ``OTEL_EXPORTER_OTLP_ENDPOINT`` would
export.  Tests therefore never touch the network.

Prefork rule
------------
Never call :func:`init_telemetry` in the Celery *parent* (``worker_init``): the
exporter's background thread would live in the wrong process after fork.  The
worker wiring in ``src/workers/celery_app.py`` does it per child in
``worker_process_init`` (which the solo pool also sends).

Sampling decision (the 15s relay pass)
--------------------------------------
No head sampling: everything is recorded at 100%.  ``relay_domain_events`` runs
every 15s = 5,760 passes/day; with beat's ``apply_async`` span plus the worker's
``run`` span that is ~345k spans/month before any events are carried -- a few
percent of Logfire's included volume -- and the ticket's acceptance check is
that per-hour relay span counts match the beat schedule, which sampling would
break.  Passes that carry events add their agent spans on top; that, not the
idle pass, is what grows with traffic.  Escape hatches, in order: the SDK's
global ``LOGFIRE_TRACE_SAMPLE_RATE`` env var (not per task), then a per-task
sampler, which needs a ``sampling`` hook in ``fleetmule_agents``'
``configure_observability`` (it owns the ``logfire.configure`` call) -- do not
re-call ``logfire.configure`` here to add one, it would reset the service name
and token.  Re-evaluate against the real monthly volume after staging.
"""

from __future__ import annotations

import threading
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

API_SERVICE = "fm-api"
WORKER_SERVICE = "fm-worker"
BROWSER_WORKER_SERVICE = "fm-browser-worker"
BEAT_SERVICE = "fm-beat"

# Queues only the Chromium image consumes (Dockerfile.browser-worker).
_BROWSER_QUEUES = frozenset({"clearinghouse", "permits"})

_FLUSH_TIMEOUT_MS = 3000

_lock = threading.Lock()
_service_name: str = API_SERVICE
_celery_instrumented = False
# True once this process applied telemetry.  A forked child inherits the parent's
# value, and the parent never calls init_telemetry (see "Prefork rule"), so it
# is False until the child's own worker_process_init ran.
_applied = False


def process_service_name() -> str:
    """The ``service.name`` this process reports under (``fm-api`` by default)."""
    return _service_name


def logfire_defaults(s: Any) -> dict[str, Any]:
    """The ``logfire_*`` AgentsConfig fields derived from settings.

    The one place these defaults live: :func:`init_telemetry` and
    ``agents_setup.configure_agents`` both build from it, so the config
    fingerprint ``configure_observability`` compares is identical and the later
    ``configure()`` call in an agent task is a no-op rather than a reconfigure
    that would swap this process's service name back.
    """
    token = s.LOGFIRE_TOKEN.get_secret_value() if s.LOGFIRE_TOKEN else None
    return {
        "logfire_enabled": s.LOGFIRE_ENABLED,
        "logfire_token": token or None,
        "logfire_service_name": process_service_name(),
        "logfire_environment": s.ENV,
        "logfire_include_content": s.LOGFIRE_INCLUDE_CONTENT,
        # The API access log's ``path`` is already credential-redacted
        # (``logging_middleware._SECRET_PATH_SEGMENTS``) and carries no query
        # string; without this Logfire's scrubber rewrites every /auth/* and
        # /credentials path to "[Scrubbed due to 'auth']" (ENG-1034). Workers
        # have no such redaction, so they keep the scrubber. Ignored by a
        # fleetmule-agents release that predates the field.
        "logfire_unscrubbed_attributes": (
            ("path",) if process_service_name() == API_SERVICE else ()
        ),
    }


def worker_service_name(app: Any) -> str:
    """``fm-browser-worker`` for a worker consuming only browser queues."""
    try:
        consumed = {str(q) for q in app.amqp.queues.consume_from}
    except Exception:
        consumed = set()
    if consumed and consumed <= _BROWSER_QUEUES:
        return BROWSER_WORKER_SERVICE
    return WORKER_SERVICE


def init_telemetry(service_name: str, *, instrument_celery: bool = True) -> bool:
    """Configure Logfire for this process.  Idempotent; never raises.

    Returns True when telemetry was applied (enabled), False when it is off.
    """
    global _service_name, _celery_instrumented, _applied  # noqa: PLW0603

    try:
        from src.settings import get_settings  # noqa: PLC0415

        with _lock:
            _service_name = service_name
            s = get_settings()
            fields = logfire_defaults(s)
            # Same precedence as agents_setup: AGENTS_CONFIG JSON keys win.
            for key, value in (s.AGENTS_CONFIG or {}).items():
                if key.startswith("logfire_"):
                    fields[key] = value
            if not fields["logfire_enabled"]:
                logger.debug("telemetry_disabled", service_name=service_name)
                return False

            from fleetmule_agents.core.config import AgentsConfig  # noqa: PLC0415
            from fleetmule_agents.core.observability import (  # noqa: PLC0415
                configure_observability,
            )

            # google_api_key is required by the model but unused here: this
            # config only carries logfire_* fields into configure_observability.
            configure_observability(
                AgentsConfig(google_api_key="telemetry-only", **fields)
            )
            _applied = True

            if instrument_celery and not _celery_instrumented:
                _celery_instrumented = _instrument_celery()
            return True
    except Exception:
        logger.warning(
            "telemetry_init_failed", service_name=service_name, exc_info=True
        )
        return False


def _instrument_celery() -> bool:
    """``logfire.instrument_celery()`` if its extra is installed, else skip.

    ``logfire[celery]`` (``opentelemetry-instrumentation-celery``) is not in
    the lock yet; until the release flow adds it, telemetry still works and only
    task spans / API->worker parenting are missing.  Logged once per process.
    """
    import importlib.util  # noqa: PLC0415

    try:
        present = importlib.util.find_spec("opentelemetry.instrumentation.celery")
    except ImportError:
        present = None
    if present is None:
        logger.warning(
            "celery_instrumentation_unavailable",
            hint="install the logfire[celery] extra",
        )
        # True: do not retry or re-log in this process.
        return True

    import logfire  # noqa: PLC0415

    logfire.instrument_celery()
    return True


def flush_telemetry(timeout_millis: int = _FLUSH_TIMEOUT_MS) -> None:
    """Block (bounded) until buffered spans are exported.  Never raises."""
    if not _applied:
        return
    try:
        import logfire  # noqa: PLC0415

        logfire.force_flush(timeout_millis=timeout_millis)
    except Exception:
        logger.warning("telemetry_flush_failed", exc_info=True)


def _reset_for_tests() -> None:
    global _service_name, _celery_instrumented, _applied  # noqa: PLW0603
    _service_name = API_SERVICE
    _celery_instrumented = False
    _applied = False
