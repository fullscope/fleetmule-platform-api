from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings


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
    DEBUG_SEED_DEV_DUMMY_DATA: bool = False
    DEBUG_GRANT_ADMIN_GOOGLE_LOGINS: bool = False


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

    # AWS
    AWS_ACCESS_KEY_ID: str = Field("", validation_alias="AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = Field("", validation_alias="AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = Field("us-west-2", validation_alias="AWS_REGION")
    AWS_S3_BUCKET_NAME: str = Field(
        "fleetmule-documents-dev", validation_alias="AWS_S3_BUCKET_NAME"
    )

    # Google OAuth2 Credentials
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""

    # Email
    RESEND_API_KEY: str = Field("", validation_alias="APP_RESEND_API_KEY")
    FRONTEND_BASE_URL: str = Field(
        "http://localhost:5173", validation_alias="APP_FRONTEND_BASE_URL"
    )

    # Application Agent
    GOOGLE_API_KEY: str = Field("", validation_alias="GOOGLE_API_KEY")

    # FMCSA
    FMCSA_WEBKEY: str = ""

    # Checkr
    CHECKR_API_KEY: str = Field("", validation_alias="CHECKR_API_KEY")

    # FMCSA Clearinghouse
    FMCSA_CLEARINGHOUSE_API_KEY: str = Field(
        "", validation_alias="FMCSA_CLEARINGHOUSE_API_KEY"
    )

    # Twilio SMS
    TWILIO_ACCOUNT_SID: str = Field("", validation_alias="TWILIO_ACCOUNT_SID")
    TWILIO_AUTH_TOKEN: str = Field("", validation_alias="TWILIO_AUTH_TOKEN")
    TWILIO_PHONE_NUMBER: str = Field("", validation_alias="TWILIO_PHONE_NUMBER")

    # Telegram
    TELEGRAM_BOT_TOKEN: str = Field("", validation_alias="TELEGRAM_BOT_TOKEN")
    TELEGRAM_HIRING_CHAT_ID: str = Field("", validation_alias="TELEGRAM_HIRING_CHAT_ID")
