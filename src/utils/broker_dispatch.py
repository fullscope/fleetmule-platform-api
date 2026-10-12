"""Hand a Celery enqueue off the request path.

``task.delay()`` is a blocking call: it opens a broker connection, publishes,
and (with a Redis result backend) subscribes for the result. With Redis down
that is a retry loop measured in tens of seconds, and called from an ``async``
handler it also stalls the event loop. A post-save dispatch is a nicety the
scheduled sweeps back-stop, so it must never hold the HTTP response.

``dispatch_off_request`` runs the enqueue on a small worker pool, logs a failure
and moves on. Callers that need the enqueue to have happened (the relay, workers)
keep calling ``.delay`` / ``.apply_async`` directly.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="broker-dispatch")


def _run(label: str, fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.warning(
            "post_save_dispatch_failed",
            dispatch=label,
            args=args,
            exc_info=True,
        )


def dispatch_off_request(
    label: str, fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> None:
    """Run ``fn(*args, **kwargs)`` (e.g. ``task.delay``) without blocking the caller."""
    try:
        _executor.submit(_run, label, fn, args, kwargs)
    except Exception:
        logger.warning(
            "post_save_dispatch_not_scheduled", dispatch=label, exc_info=True
        )
