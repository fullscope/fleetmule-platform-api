"""``dispatch_off_request`` must never keep the process alive."""

import subprocess
import sys
import textwrap
import threading
import time

from src.utils import broker_dispatch


def test_dispatch_runs_the_job_on_a_daemon_thread():
    ran = threading.Event()
    seen: dict = {}

    def job():
        seen["daemon"] = threading.current_thread().daemon
        ran.set()

    pool = broker_dispatch._DaemonPool(max_workers=2, thread_name_prefix="t")
    pool.submit(broker_dispatch._run, "x", job, (), {})

    assert ran.wait(5)
    assert seen["daemon"] is True


def test_a_failing_job_is_logged_and_the_pool_keeps_working():
    ran = threading.Event()
    pool = broker_dispatch._DaemonPool(max_workers=1, thread_name_prefix="t")

    def boom():
        raise RuntimeError("broker down")

    pool.submit(broker_dispatch._run, "boom", boom, (), {})
    pool.submit(broker_dispatch._run, "ok", ran.set, (), {})

    assert ran.wait(5)


def test_process_exits_promptly_with_an_enqueue_stuck_on_the_broker():
    code = textwrap.dedent(
        """
        import time
        from src.utils.broker_dispatch import dispatch_off_request
        for _ in range(6):
            dispatch_off_request("stuck", time.sleep, 60)
        """
    )
    started = time.monotonic()
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
    assert time.monotonic() - started < 20
