import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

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
    ChatSettings,
    SecuritySettings,
    BaseSettings,
):
    APP_NAME: str = "Application"
    ENV: EnvironmentType = "dev"
    DEBUG: bool = True
    ENABLE_DOCS: bool = True
    LOG_LEVEL: LogLevelType = "DEBUG"

    # Max PDF pages sent to Claude vision for overlay field detection (cost guard).
    # Prod should set APP_MAX_AI_DETECT_PAGES on the worker task def; unset uses 50.
    MAX_AI_DETECT_PAGES: int = Field(default=50, ge=1, le=500)
    # Pages per Claude vision call inside detect_overlay_fields (batched under MAX).
    # Default 2. A hung batch times out (~90s) and those pages fail instead of
    # killing the job. Prod should set APP_AI_DETECT_PAGES_PER_BATCH on the
    # worker; local .env can use 1 for cheaper / tighter iteration.
    AI_DETECT_PAGES_PER_BATCH: int = Field(default=2, ge=1, le=50)
    # Output token budget per batch (dense checkbox pages need headroom).
    AI_DETECT_MAX_OUTPUT_TOKENS: int = Field(default=16384, ge=4096, le=64000)

    # Which engine detect_overlay_fields() uses.
    #   "claude"        — the pure-vision pipeline (Claude regresses bboxes).
    #   "extend_hybrid" — Extend.ai detect_form supplies geometry, Claude only
    #                     supplies e-sign semantics (labels, signer roles,
    #                     auto-fill, required).
    # Default stays "claude" until the hybrid is validated in staging.
    ESIGN_DETECT_ENGINE: Literal["claude", "extend_hybrid"] = "claude"
    # When the hybrid engine cannot reach Extend (unconfigured, API error), fall
    # back to the Claude pipeline instead of failing the job.
    ESIGN_DETECT_FALLBACK_TO_CLAUDE: bool = True
    # Page guard for Extend detect_form specifically (billed per page, 2 credits
    # each), independent of MAX_AI_DETECT_PAGES.
    EXTENDAI_MAX_DETECT_PAGES: int = Field(default=50, ge=1, le=500)
    # USD per Extend credit, used to price detect_form usage records.
    EXTENDAI_CREDIT_USD: float = Field(default=0.0125, ge=0.0)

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
        overrides: dict = {
            "DEBUG": False,
            "LOG_LEVEL": "INFO",
            "ENV": "prod",
            "ENABLE_DOCS": False,
        }
        # File logging defaults off in prod: the rotating file handlers do
        # synchronous writes inside the event loop and nothing reads the
        # files in a container; stdout logging is unaffected. Guarded on the
        # env var because init kwargs outrank env in pydantic-settings — an
        # explicit APP_LOG_FILE_ENABLED must still win.
        if "APP_LOG_FILE_ENABLED" not in os.environ:
            overrides["LOG_FILE_ENABLED"] = False
        return Settings(**overrides)
    return Settings()


# ``settings`` is intentionally NOT instantiated at module-import time.
# A module-level ``settings = get_settings()`` call was removed because it
# froze the lru_cache before tests could monkeypatch dependencies, defeating
# per-test settings overrides.  Import ``get_settings`` and call it at the
# point of use, or use the lazy ``settings`` re-export in ``__init__.py``.
#
# Callers that did ``from src.settings import settings`` continue to work
# because ``__init__.py`` resolves ``settings`` lazily via ``__getattr__``.


if __name__ == "__main__":
    print(get_settings().model_dump_json(indent=2))
