from typing import Any

from pydantic import BaseModel, Field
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
        elif "postgresql" in self.DATABASE_URL:
            options.update({"pool_size": 20, "max_overflow": 10, "pool_pre_ping": True})

        self.DB_ENGINE_OPTIONS = options


class DebuggingSettings(BaseSettings):
    DEBUG_MOCK_EMAIL_SERVICE: bool = False
    DEBUG_MOCK_SMS_SERVICE: bool = False
    DEBUG_SEED_DEV_DUMMY_DATA: bool = False
    DEBUG_GRANT_ADMIN_GOOGLE_LOGINS: bool = False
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
    API_HOST: str | None = "127.0.0.1"
    API_PORT: int | None = 8000

    FRONTEND_BASE_URL: str = Field(
        "http://localhost:5173", validation_alias="APP_FRONTEND_BASE_URL"
    )
    # Publicly reachable base URL of this API, used when registering third-party
    # webhooks (AgentMail, Telegram, Twilio SMS) at startup. In production this
    # should be the HTTPS domain that receives inbound webhook POSTs. In local
    # dev, typically an ngrok/loca.lt tunnel. Leave empty to disable
    # auto-registration entirely.
    API_BASE_URL: str = Field("", validation_alias="APP_API_BASE_URL")

    fmcsa_clearinghouse_service_settings: FmcsaClearinghouseServiceSettings = Field(
        default_factory=FmcsaClearinghouseServiceSettings
    )
