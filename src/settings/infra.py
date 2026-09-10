from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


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
    # Base URL of the driver portal (fleetmule-driver-web). Candidate-facing
    # application links point here rather than at the carrier app, so a driver
    # applies from — and keeps — one portable profile across carriers.
    DRIVER_PORTAL_BASE_URL: str = Field(
        "http://localhost:5174", validation_alias="APP_DRIVER_PORTAL_BASE_URL"
    )
    # Which application flow a carrier's universal link points at.
    #
    #   true  — the driver portal (DRIVER_PORTAL_BASE_URL/apply/<token>): the
    #           driver builds one portable profile and reuses it for every
    #           carrier they apply to.
    #   false — the carrier app's own intake form
    #           (FRONTEND_BASE_URL/apply/start/<token>): a one-off lead whose
    #           data stays with this carrier.
    #
    # A kill switch for the newer flow, not a per-carrier preference — flip it
    # back and newly-copied links revert without a deploy. Links already in the
    # wild keep working either way: the carrier app's /apply/start route
    # forwards to the portal when this is on, and the portal's own link keeps
    # resolving when it is off.
    #
    # This is the ONLY place the feature is configured. `fleetmule-platform-web`
    # deliberately has no flag of its own — its /apply/start route reads this
    # one from GET /public/apply/config — so the link this API hands carriers
    # and the route that receives it cannot disagree.
    DRIVER_PORTAL_APPLY_ENABLED: bool = Field(
        True, validation_alias="APP_DRIVER_PORTAL_APPLY_ENABLED"
    )
    # Publicly reachable base URL of this API, used when registering third-party
    # webhooks (AgentMail, Telegram, Twilio SMS) at startup. In production this
    # should be the HTTPS domain that receives inbound webhook POSTs. In local
    # dev, typically an ngrok/loca.lt tunnel. Leave empty to disable
    # auto-registration entirely.
    API_BASE_URL: str = Field("", validation_alias="APP_API_BASE_URL")

    # Comma-separated list of trusted proxy IPs/CIDRs for ProxyHeadersMiddleware.
    # Default "*" trusts all origins (common behind AWS ALB/ECS where the ALB IP
    # is dynamic within the VPC CIDR).  In stricter deployments set this to the
    # actual proxy/load-balancer addresses, e.g. "10.0.0.0/8,172.16.0.0/12".
    # Env var: APP_PROXY_TRUSTED_HOSTS
    PROXY_TRUSTED_HOSTS: str = "*"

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
