import os
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings

_MIN_BOT_API_KEY_LENGTH = 32

# Environments where the BOT_API_KEY length is strictly enforced.
# In dev/test environments the validator is intentionally skipped so that
# developers can run the server locally without generating a full-length key.
_STRICT_ENVS = {"prod", "staging"}


class SecuritySettings(BaseSettings):
    SECRET_KEY: SecretStr = ""

    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CORS_ORIGINS: str = ""

    ENCRYPTION_KEY: str = Field("", validation_alias="APP_ENCRYPTION_KEY")

    BOT_API_KEY: str = ""

    MCP_PATH: str = "/mcp"
    # Deprecated alias served during the one-release migration window.
    # Set to "" to disable the alias immediately once all external clients
    # have migrated to MCP_PATH ("/mcp").
    MCP_DEPRECATED_PATH: str = "/mcp-9f7b2c4e1a3d"
    # RFC 8594 Sunset date emitted on every response served through the
    # deprecated path.  Must be in RFC 1123 format.  Override via
    # APP_MCP_DEPRECATED_SUNSET_DATE to adjust the migration deadline without
    # a code deploy.
    MCP_DEPRECATED_SUNSET_DATE: str = "Wed, 01 Jul 2026 00:00:00 GMT"
    MCP_BASE_URL: str = ""  # Public URL for MCP OAuth callbacks

    # MCP JWT token TTL in seconds (default 5 minutes).
    MCP_TOKEN_TTL_SECONDS: int = 300

    # Clock-skew leeway added to jwt.decode() for MCP tokens (seconds).
    # 30 seconds covers typical NTP drift between containers / AZs without
    # burning an unreasonable fraction of the 5-minute token lifetime.
    MCP_JWT_LEEWAY_SECONDS: int = 30

    # Phase 5 — External MCP hardening.
    #
    # All three observation flags follow the Claude-safety rollout pattern:
    # ship behind ``log_only`` mode → observe 48h → flip to ``enforce``.

    # P5.1 — Strict first-use-per-session JTI enforcement (fail-closed when
    # the Redis JTI cache is unavailable). When False, a soft-fail mode is
    # used which logs but permits the request.
    MCP_STRICT_JTI: bool = False

    # P5.2 — ``Origin`` header validation mode.
    MCP_VALIDATE_ORIGIN: Literal["off", "log_only", "enforce"] = "log_only"
    # Allowlist of valid MCP ``Origin`` headers (exact match).
    MCP_ORIGIN_ALLOWLIST: list[str] = Field(default_factory=list)

    # P5.3 — RFC 8707 ``resource``/``aud`` binding for Google OAuth tokens.
    MCP_STRICT_AUD: Literal["off", "log_only", "enforce"] = "log_only"
    # Expected audience value for MCP OAuth tokens (e.g. the MCP base URL).
    MCP_EXPECTED_AUD: str | None = None

    # P5.5 — Session → client_id binding mode.
    MCP_SESSION_CLIENT_BINDING: Literal["off", "log_only", "enforce"] = "log_only"

    # P5.6 — Per-user rate limit for the MCP sub-app (slowapi syntax).
    MCP_RATE_LIMIT_MODE: Literal["off", "log_only", "enforce"] = "log_only"
    MCP_RATE_LIMIT: str = "100/minute"

    # When True (default for this release), the legacy ``bot:<id>:<hmac>``
    # token format and the ``X-Telegram-User-Id`` header are still accepted.
    # Set to False in the next release once all callers have migrated to JWTs.
    MCP_LEGACY_BOT_TOKEN_ACCEPTED: bool = True

    @model_validator(mode="after")
    def _validate_bot_api_key(self) -> "SecuritySettings":
        """Refuse to boot in prod/staging with an empty/short BOT_API_KEY when
        any MCP/chat surface is active.

        A short or empty key means HS256 will silently agree on both sides of
        the verification handshake, making token forgery trivial.

        The check fires when ALL of the following are true:
        - ``APP_ENV`` is ``prod`` or ``staging`` (strict environments), AND
        - ``CHAT_ENABLED`` is True or ``MCP_BASE_URL`` is set (non-empty), AND
        - ``len(BOT_API_KEY) < 32``.

        In dev/test the validator is skipped so developers can run the server
        without needing a production-grade key.  For extra safety in dev see
        the belt-and-suspenders guard in ``_configure_agents()`` in main.py.

        Generate a secure key with::

            python -c 'import secrets; print(secrets.token_urlsafe(48))'
        """
        env = os.environ.get("APP_ENV", "dev").lower()
        if env not in _STRICT_ENVS:
            return self

        chat_enabled: bool = getattr(self, "CHAT_ENABLED", False)
        needs_key = chat_enabled or bool(self.MCP_BASE_URL)
        if needs_key and len(self.BOT_API_KEY) < _MIN_BOT_API_KEY_LENGTH:
            current_length = len(self.BOT_API_KEY)
            raise ValueError(
                f"BOT_API_KEY must be at least {_MIN_BOT_API_KEY_LENGTH} characters "
                f"when CHAT_ENABLED=True or MCP_BASE_URL is set. "
                f"Current length: {current_length}. "
                f"Generate a secure key with: "
                f"python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return self
