"""Shared worker-side bootstrapping for headless Molly runs.

Celery workers never run the FastAPI lifespan, so anything the app normally
wires at startup — the ``fleetmule_agents`` configuration, the chat model
chain — has to be established inside the task. Every unattended runner (the
scheduled cron agent, the event agent, the digest rewrite) needs exactly that,
so it lives here rather than in whichever task module happened to need it first.
"""

import structlog

logger = structlog.get_logger()


class WorkerAgentsUnavailable(RuntimeError):
    """Raised when ``fleetmule_agents`` cannot be configured in this worker.

    The message is operator-facing: it names the settings to check, and
    callers surface it on the run record rather than to an end user.
    """


def ensure_worker_agents_configured() -> None:
    """Configure ``fleetmule_agents`` in this worker process if not already done.

    Deliberately lazy rather than hooked onto ``worker_process_init``: a
    worker that never runs an agent task never pays the configuration cost
    (API keys, model chains, provider setup), and paying it once on first use
    is irrelevant next to a full agent run.  That still holds, and only the
    *agents* configuration stays lazy.

    Telemetry is the exception, and is eager (``src/telemetry.py``, called from
    ``init_worker_logging``): it costs one SDK configure with no model or DB
    work, and it must exist before the first task so that every task - not just
    the five that reach this function - gets a span and agent spans have a
    parent.  When this function later calls ``configure_agents()`` its
    ``logfire_*`` fields come from ``telemetry.logfire_defaults``, so the
    fingerprint matches and Logfire is not reconfigured.

    Raises:
        WorkerAgentsUnavailable: configuration failed (missing API keys,
            chat disabled) — the run cannot proceed.
    """
    from src.agents_setup import (  # noqa: PLC0415
        configure_agents,
        is_agents_configured,
    )

    if is_agents_configured():
        return
    if not configure_agents():
        raise WorkerAgentsUnavailable(
            "AI agents not configured on worker — check APP_CHAT_ENABLED / "
            "APP_AGENTS_CONFIG"
        )
