from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

from .agents import AgentSettings
from .chat import ChatSettings
from .infra import InfraSettings
from .security import SecuritySettings
from .third_party import ThirdPartySettings

load_dotenv(override=False)

EnvironmentType = Literal["dev", "test", "staging", "prod"]
LogLevelType = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(
    InfraSettings,
    ThirdPartySettings,
    AgentSettings,
    ChatSettings,
    SecuritySettings,
    BaseSettings,
):
    APP_NAME: str = "Application"
    ENV: EnvironmentType = "dev"
    DEBUG: bool = True
    ENABLE_DOCS: bool = True
    LOG_LEVEL: LogLevelType = "DEBUG"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="APP_",
        env_nested_delimiter="__",
        extra="ignore",
    )


@lru_cache
def get_settings(env: EnvironmentType | None = None) -> Settings:
    if env is None:
        env = Settings().ENV
    if env == "prod":
        return Settings(DEBUG=False, LOG_LEVEL="INFO", ENV="prod", ENABLE_DOCS=False)
    return Settings()


settings = get_settings()


if __name__ == "__main__":
    settings = get_settings()
    print(settings.model_dump_json(indent=2))
