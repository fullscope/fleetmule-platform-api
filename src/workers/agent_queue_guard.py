"""Startup guard: complain loudly when the agent queue has no consumer.

``APP_AGENT_QUEUE_NAME`` routes every agent task family (cron, event and
background agents, Autopilot, approved-action execution) to one queue. A task
sent to a queue nobody consumes is not slow, it sits in the broker and nothing
reports it. So when a worker comes up and the setting names a non-default queue,
this asks the cluster who consumes it and logs ``agent_queue_unconsumed`` at
error level when nobody answers (P4R-14).

Never blocks and never raises: the probe runs on a daemon thread after the
worker is ready, and any failure to ask is logged and swallowed. The
``agents`` worker itself consumes the queue, so it answers its own probe.
"""

from __future__ import annotations

import threading
from typing import Any

import structlog
from celery.signals import worker_ready

from src.settings import settings

logger = structlog.get_logger()

DEFAULT_QUEUE = "celery"
PROBE_TIMEOUT_SECONDS = 5.0
PROBE_ATTEMPTS = 3
# Wait for other workers' consumers to come up (rolling deploy) between tries.
PROBE_RETRY_DELAY_SECONDS = 20.0


def queue_has_consumer(app: Any, queue: str, timeout: float) -> bool | None:
    """True/False when the cluster answered, None when nobody replied at all.

    ``None`` is distinct from False: no replies means no worker is up (or the
    broker is unreachable), which :func:`check_agent_queue` treats as unconsumed
    too, but callers may want to tell the two apart.
    """
    replies = app.control.inspect(timeout=timeout).active_queues()
    if not replies:
        return None
    for queues in replies.values():
        if any(q.get("name") == queue for q in queues or []):
            return True
    return False


def check_agent_queue(
    app: Any,
    queue: str | None = None,
    *,
    timeout: float = PROBE_TIMEOUT_SECONDS,
    attempts: int = PROBE_ATTEMPTS,
    retry_delay: float = PROBE_RETRY_DELAY_SECONDS,
    sleep: Any = None,
) -> bool:
    """Return True when the agent queue is fine (default queue, or consumed).

    Logs ``agent_queue_unconsumed`` (error) when a non-default queue has no
    consumer after ``attempts`` probes. Never raises.
    """
    import time

    sleep = sleep or time.sleep
    queue = queue if queue is not None else settings.AGENT_QUEUE_NAME
    if queue == DEFAULT_QUEUE:
        return True

    result: bool | None = None
    for attempt in range(1, attempts + 1):
        try:
            result = queue_has_consumer(app, queue, timeout)
        except Exception as exc:  # broker down etc: report, never block startup
            logger.warning(
                "agent_queue_probe_failed", queue=queue, error=str(exc)[:200]
            )
            result = None
        if result:
            logger.info("agent_queue_consumed", queue=queue, attempt=attempt)
            return True
        if attempt < attempts:
            sleep(retry_delay)

    logger.error(
        "agent_queue_unconsumed",
        queue=queue,
        attempts=attempts,
        detail=(
            "AGENT_QUEUE_NAME is not the default queue but no worker answers "
            "inspect().active_queues() for it; agent tasks will sit in the "
            "broker unrun. Start the agents worker or set APP_AGENT_QUEUE_NAME=celery."
        ),
    )
    return False


def register(app: Any) -> None:
    """Connect the ``worker_ready`` probe for ``app``."""

    def _on_worker_ready(**_kwargs: Any) -> None:
        if settings.AGENT_QUEUE_NAME == DEFAULT_QUEUE:
            return
        threading.Thread(
            target=check_agent_queue,
            args=(app,),
            name="agent-queue-guard",
            daemon=True,
        ).start()

    # weak=False: the closure would otherwise be garbage collected.
    worker_ready.connect(_on_worker_ready, weak=False, dispatch_uid="agent-queue-guard")
