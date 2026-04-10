import ssl

from celery import Celery
from celery.signals import worker_init, worker_process_init

from src.settings import settings

app = Celery("fleetmule")

app.conf.update(
    broker_url=settings.REDIS_URL,
    result_backend=settings.REDIS_URL,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_time_limit=300,
    task_soft_time_limit=240,
    worker_max_tasks_per_child=100,
)

if settings.REDIS_URL and settings.REDIS_URL.startswith("rediss://"):
    ssl_options = {"ssl_cert_reqs": ssl.CERT_NONE}
    app.conf.update(
        broker_use_ssl=ssl_options,
        redis_backend_use_ssl=ssl_options,
    )

app.conf.beat_schedule = {
    "poll-due-scheduled-tasks": {
        "task": "src.workers.tasks.scheduler.poll_due_tasks",
        "schedule": 60.0,
    },
    "process-pev-retries": {
        "task": "src.workers.tasks.pev_retry.process_pev_retries",
        "schedule": 300.0,  # every 5 minutes
    },
    "poll-clearinghouse-consents": {
        "task": "src.workers.tasks.clearinghouse_consent_poll.poll_clearinghouse_consents",
        "schedule": 1800.0,  # every 30 minutes
    },
}

app.conf.include = [
    "src.workers.tasks.scheduler",
    "src.workers.tasks.automation_runner",
    "src.workers.tasks.agent_runner",
    "src.workers.tasks.pev_retry",
    "src.workers.tasks.clearinghouse_consent_poll",
    "src.workers.tasks.clearinghouse_screenshot",
    "src.workers.tasks.clearinghouse_browser",
]

app.conf.task_routes = {
    "src.workers.tasks.clearinghouse_browser.*": {"queue": "clearinghouse"},
    "src.workers.tasks.clearinghouse_screenshot.*": {"queue": "clearinghouse"},
    "src.workers.tasks.clearinghouse_consent_poll.*": {"queue": "clearinghouse"},
}


@worker_init.connect
def init_worker(**_kwargs):
    """Register unifiedchat tasks in the main process before the consumer starts.

    This must run via signal (not at module level) to avoid circular imports
    through src.unifiedchat → src.db.models → src.unifiedchat.models.
    """
    from src.unifiedchat.tasks import register_tasks

    register_tasks(app)


@worker_process_init.connect
def init_worker_logging(**_kwargs):
    """Silence httpx/httpcore loggers in Celery workers to prevent bot token leakage."""
    import logging

    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
