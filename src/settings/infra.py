from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings

#: Floor, in hours, for how old a pending scheduled run must be before it may be
#: closed as stale. Above the 1 h LLM coalesce countdown plus queueing delay.
#: Shared by the ``STALE_PENDING_RUN_HOURS`` setting and
#: ``scripts/close_stale_pending_runs.py`` so the two cannot drift.
MIN_STALE_PENDING_RUN_HOURS = 1.5


class FmcsaClearinghouseServiceSettings(BaseModel):
    headless: bool = True
    slow_mo: int = 50


class RDBSettings(BaseSettings):
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/sqlite.db"
    DB_ENGINE_OPTIONS: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Set default settings for each RDB type."""
        options: dict[str, Any] = {
            "future": True,
            # Keep bound values out of SQLAlchemy's error text, which reaches
            # Logfire through every ``error=str(exc)``: they are portal
            # passwords, 2FA seeds and drivers' details. The statement stays.
            "hide_parameters": True,
        }

        # 1. SQLite
        if "sqlite" in self.DATABASE_URL:
            options["connect_args"] = {"check_same_thread": False}

        # 2. MySQL / MariaDB logic (Async version uses aiomysql)
        elif "mysql" in self.DATABASE_URL:
            options.update(
                {
                    "pool_recycle": 3600,
                    "pool_size": 10,
                    "max_overflow": 5,
                    "pool_pre_ping": True,
                }
            )

        # 3. Postgres
        #
        # NOTE: these values do NOT reach the API's engine — that is built in
        # fleetmule-core (``fleetmule_core.db.session``) from core's own
        # Settings.DB_ENGINE_OPTIONS; tune pool behaviour there. The only
        # consumer of this dict is the Celery async bridge, which strips
        # every pool_* key for NullPool.
        elif "postgresql" in self.DATABASE_URL:
            options.update(
                {
                    "pool_size": 10,  # reduced from 20; total capacity stays 20 via overflow
                    "max_overflow": 10,
                    "pool_pre_ping": True,
                    "pool_timeout": 5,  # fail fast instead of blocking 30s (SQLAlchemy default)
                    "pool_recycle": 3600,  # recycle stale connections after 1 hour
                }
            )

        self.DB_ENGINE_OPTIONS = options


class DebuggingSettings(BaseSettings):
    DEBUG_MOCK_EMAIL_SERVICE: bool = False
    DEBUG_MOCK_SMS_SERVICE: bool = False
    DEBUG_SEED_DEV_DUMMY_DATA: bool = False
    INITIAL_ADMIN_EMAIL: str | None = None


class LoggingSettings(BaseSettings):
    LOG_FILE_ENABLED: bool = True
    LOG_FILE_PATH: str = "data/logs/app.log"
    LOG_ACCESS_FILE_PATH: str = "data/logs/access.log"
    LOG_DEBUG_FILE_PATH: str = "data/logs/debug.log"
    LOG_ACCESS_LOGGER_NAME: str = "access"
    LOG_DEBUG_LOGGER_NAME: str = "debug"


class InfraSettings(RDBSettings, DebuggingSettings, LoggingSettings):
    REDIS_URL: str | None = "redis://localhost:6379/0"

    # Celery queue for the long-running agent tasks (Molly orchestrator runs,
    # background agent jobs, Autopilot). A cron_agent run is allowed 1800s;
    # the default queue is served at concurrency=2 and also carries the 60s
    # scheduler heartbeat, so two concurrent agent runs stall every timed job
    # on the platform for as long as they take.
    #
    # Defaults to the default queue on purpose: a task routed to a queue no
    # worker consumes is not slow — it sits in the broker unconsumed, and
    # nothing reports it. Set this to "agents" (APP_AGENT_QUEUE_NAME) only once
    # a worker is actually consuming that queue in the target environment.
    AGENT_QUEUE_NAME: str = Field(
        default="celery",
        description=(
            "Queue name for agent task families. Only change this once a "
            "worker consuming that queue is running in the environment."
        ),
    )

    # A `scheduled_task_runs` row still `pending` this long after creation will
    # never start (message never published, or lost in an outage). Must stay
    # above the longest legitimate countdown (LLM coalesce, 3600 s) plus Celery
    # queueing delay. See sweep_stale_pending_runs (P4R-08).
    STALE_PENDING_RUN_HOURS: float = Field(
        default=6.0,
        ge=MIN_STALE_PENDING_RUN_HOURS,
        description=(
            "Age in hours after which a still-pending scheduled run is closed "
            "as failed by the pending sweeper."
        ),
    )

    # Retention for the event pipeline's tables (P4R-12). ``domain_events``
    # grows ~1k rows a day; event-triggered ``scheduled_task_runs`` with it.
    # Published events are history once every subscriber has run, so 90 days;
    # dead letters are kept twice as long because they are the evidence for a
    # replay after a fix ships. See ``prune_domain_events``.
    DOMAIN_EVENT_RETENTION_DAYS: int = Field(
        default=90,
        ge=1,
        description="Delete published domain events older than this many days.",
    )
    DOMAIN_EVENT_DEAD_LETTER_RETENTION_DAYS: int = Field(
        default=180,
        ge=1,
        description="Delete dead-lettered domain events older than this many days.",
    )
    EVENT_RUN_RETENTION_DAYS: int = Field(
        default=90,
        ge=1,
        description=(
            "Delete finished (success/failed) event-triggered scheduled runs "
            "older than this many days."
        ),
    )

    @field_validator("AGENT_QUEUE_NAME")
    @classmethod
    def _agent_queue_name_is_usable(cls, v: str) -> str:
        """Reject blank or padded queue names, and strip what we accept.

        This value is used verbatim as a routing target, so a stray space in
        the env var (``APP_AGENT_QUEUE_NAME="agents "``) sends every agent task
        to a queue no worker is subscribed to. Nothing raises: the tasks are
        accepted by the broker and simply never run, which is the one failure
        mode this setting exists to prevent.
        """
        cleaned = v.strip()
        if not cleaned:
            raise ValueError(
                "AGENT_QUEUE_NAME must not be blank. Use the default queue "
                'name ("celery") unless a worker is serving another queue.'
            )
        return cleaned

    API_HOST: str | None = "127.0.0.1"
    API_PORT: int | None = 8000

    FRONTEND_BASE_URL: str = Field(
        "http://localhost:5173", validation_alias="APP_FRONTEND_BASE_URL"
    )
    # Base URL of the driver portal (fleetmule-driver-web). Every application
    # link points here rather than at the carrier app, so a driver applies
    # from — and keeps — one portable profile across carriers.
    #
    # This is the only origin an apply link is ever built on. The carrier app
    # no longer hosts an application flow of its own: its legacy
    # ``/apply/start/<token>`` route forwards here unconditionally, so links
    # already printed on a flyer or sent by SMS keep working.
    DRIVER_PORTAL_BASE_URL: str = Field(
        "http://localhost:5174", validation_alias="APP_DRIVER_PORTAL_BASE_URL"
    )
    # Publicly reachable base URL of this API, used when registering third-party
    # webhooks (AgentMail, Telegram, Twilio SMS) at startup. In production this
    # should be the HTTPS domain that receives inbound webhook POSTs. In local
    # dev, typically an ngrok/loca.lt tunnel. Leave empty to disable
    # auto-registration entirely.
    API_BASE_URL: str = Field("", validation_alias="APP_API_BASE_URL")

    # Comma-separated list of trusted proxy IPs/CIDRs for ProxyHeadersMiddleware.
    # With "*" uvicorn takes the *leftmost* X-Forwarded-For entry as the client,
    # and the client writes that entry itself — an ALB appends to whatever the
    # client sent — so every per-IP limit and logged IP can be chosen by the
    # caller. Behind the ALB, name its subnets (the ALB IP moves within them) so
    # the client is the address the ALB saw. Env var: APP_PROXY_TRUSTED_HOSTS
    PROXY_TRUSTED_HOSTS: str = "*"

    # Largest request body the API accepts, in bytes. Above every route's own
    # limit (incident attachments take 100 MB) plus multipart overhead; routes
    # keep their smaller limits. Env var: APP_MAX_REQUEST_BODY_BYTES
    MAX_REQUEST_BODY_BYTES: int = 110 * 1024 * 1024

    @field_validator("PROXY_TRUSTED_HOSTS")
    @classmethod
    def _proxy_trusted_hosts_not_blank(cls, v: str) -> str:
        """Reject blank strings — they produce an empty trusted-hosts list
        which silently strips all X-Forwarded-For headers, breaking IP-based
        rate limiting and audit logging with no visible startup error.
        """
        if not v.strip():
            raise ValueError(
                "PROXY_TRUSTED_HOSTS must not be blank. "
                'Use "*" to trust all proxies, or provide specific IPs/CIDRs.'
            )
        return v

    fmcsa_clearinghouse_service_settings: FmcsaClearinghouseServiceSettings = Field(
        default_factory=FmcsaClearinghouseServiceSettings
    )
