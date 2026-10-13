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

import queue
import threading
from collections.abc import Callable
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class _DaemonPool:
    """A small pool of daemon threads with the ``submit`` shape of an executor.

    ``concurrent.futures.ThreadPoolExecutor`` joins its threads at interpreter
    exit, so one enqueue stuck on a dead broker holds the whole process open
    after everything else has finished (a worker or API shutdown, a pytest run
    that has already printed its summary). A post-save dispatch is best-effort
    by contract, so these threads are daemons: whatever is still in flight at
    exit is dropped, and the scheduled sweeps pick the work up.
    """

    def __init__(self, max_workers: int, thread_name_prefix: str) -> None:
        self._max_workers = max_workers
        self._prefix = thread_name_prefix
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._idle = 0

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self._queue.put((fn, args, kwargs))
        with self._lock:
            if self._idle > 0 or len(self._threads) >= self._max_workers:
                return
            thread = threading.Thread(
                target=self._work,
                name=f"{self._prefix}_{len(self._threads)}",
                daemon=True,
            )
            self._threads.append(thread)
        thread.start()

    def _work(self) -> None:
        while True:
            with self._lock:
                self._idle += 1
            fn, args, kwargs = self._queue.get()
            with self._lock:
                self._idle -= 1
            try:
                fn(*args, **kwargs)
            except Exception:  # noqa: BLE001 - ``_run`` logs; never kill the thread
                pass


_executor = _DaemonPool(max_workers=4, thread_name_prefix="broker-dispatch")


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
