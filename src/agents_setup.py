"""Bootstrap ``fleetmule_agents`` configuration.

Extracted from ``src/main.py`` so that Celery worker processes — which never
run the FastAPI lifespan — can configure the ``fleetmule_agents`` package on
demand, ahead of running the Molly orchestrator for ``cron_agent`` scheduled
tasks (see ``src/workers/tasks/agent_runner.py``).

The API process still calls ``configure_agents()`` once at lifespan startup
(see ``src/main.py``); Celery workers call it lazily on first use from within
the task itself.
"""

from typing import Any

import structlog

from src.settings import get_settings
from src.settings.chat import CHAT_MAX_FILE_BYTES, CHAT_MAX_FILES_PER_TURN

logger = structlog.get_logger()

# Tracks whether fleetmule_agents was configured successfully in this process.
# Chat endpoints consult this via `is_agents_configured()` to return 503
# instead of raising RuntimeError from `current_config()` on every request.
# The cron agent runner consults it to fail a run with an actionable message
# instead of crashing deep inside orchestrator construction.
_agents_configured: bool = False


def is_agents_configured() -> bool:
    """Return whether the fleetmule_agents package was configured in this process."""
    return _agents_configured


def configure_agents() -> bool:
    """Configure the fleetmule_agents package from application settings.

    Safe to call from the FastAPI lifespan (once, at startup) or lazily from
    a Celery worker task (first cron_agent execution in the process). No-op
    when APP_CHAT_ENABLED is False so the package is never initialised (and
    its google_api_key requirement never triggers) in deployments that don't
    use the chat feature.

    Configuration is read from ``APP_AGENTS_CONFIG`` (a single JSON env var
    whose keys map 1:1 to ``fleetmule_agents.AgentsConfig`` fields).  API keys
    set as individual env vars (``APP_GOOGLE_API_KEY``, etc.) are merged in as
    fallbacks when not present in the JSON.  Computed fields
    (``api_base_url``, ``redis_url``) are auto-filled from other settings when
    not specified in the JSON.

    Returns:
        True if fleetmule_agents was configured successfully, False otherwise
        (feature disabled, missing/invalid config, or ``configure()`` raised).
    """
    global _agents_configured

    s = get_settings()
    if not s.CHAT_ENABLED:
        return _agents_configured

    # Belt-and-suspenders guard: BOT_API_KEY must be non-empty when chat is
    # enabled.  SecuritySettings.model_validator should have already caught
    # this at startup, but if settings were loaded via an unusual path (e.g.
    # in tests that bypass validation) we must not configure agents with a
    # broken signing key.
    if len(s.BOT_API_KEY.get_secret_value()) < 32:
        logger.error(
            "agents_configure_failed",
            reason=(
                "BOT_API_KEY must be at least 32 characters when CHAT_ENABLED=True. "
                "Generate a secure key with: "
                "python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            ),
        )
        return _agents_configured

    try:
        from fleetmule_agents import AgentsConfig, configure  # noqa: PLC0415

        from src.telemetry import logfire_defaults  # noqa: PLC0415

        config_dict: dict[str, Any] = dict(s.AGENTS_CONFIG) if s.AGENTS_CONFIG else {}

        # Merge individual API key env vars as fallbacks (secrets managers
        # often inject keys as separate env vars rather than in a JSON blob).
        for json_key, attr in (
            ("google_api_key", "GOOGLE_API_KEY"),
            ("openai_api_key", "OPENAI_API_KEY"),
            ("anthropic_api_key", "ANTHROPIC_API_KEY"),
            ("deepseek_api_key", "DEEPSEEK_API_KEY"),
            ("telegram_bot_token", "TELEGRAM_BOT_TOKEN"),
        ):
            if json_key not in config_dict:
                secret_val = getattr(s, attr, None)
                val = secret_val.get_secret_value() if secret_val is not None else None
                if val:
                    config_dict[json_key] = val

        # Auto-compute fields when not present in the JSON. Prefer the
        # externally-reachable APP_API_BASE_URL: the Celery worker runs the
        # Molly orchestrator too, and its container has no local API listener,
        # so a localhost default would break the agents' Tier-2 REST tools
        # there. Fall back to loopback only when API_BASE_URL is unset (dev).
        config_dict.setdefault(
            "api_base_url",
            s.API_BASE_URL or f"http://localhost:{s.API_PORT or 8000}",
        )
        config_dict.setdefault("frontend_base_url", s.FRONTEND_BASE_URL)

        # Same-leg retries are the agents package's (CS-17): CHAT_PER_MODEL_RETRIES
        # counts attempts, ``model_leg_retries`` counts the extra ones. A chain
        # left with one leg (one provider key) has nowhere to fail over to, so it
        # gets them too, as the web chat's own retry wrapper always gave it.
        # Keys the pinned agents release does not know are ignored by pydantic.
        config_dict.setdefault("model_leg_retries", s.CHAT_PER_MODEL_RETRIES - 1)
        config_dict.setdefault("model_lone_leg_retries", s.CHAT_PER_MODEL_RETRIES - 1)
        config_dict.setdefault(
            "model_leg_retry_backoff_seconds", s.CHAT_RETRY_BACKOFF_MS / 1000.0
        )
        # History and file-reading budgets are the facade's now (CS-18/CS-19).
        # The config is per process, so these are fleetmule-api's alone (the
        # Telegram bot has its own): history counts model messages (a tool round
        # is two), so the web's is 60 and ``history_max_tokens`` is the bound.
        config_dict.setdefault("history_max_messages", s.CHAT_MAX_HISTORY_MESSAGES)
        config_dict.setdefault("history_max_tokens", s.CHAT_MAX_HISTORY_TOKENS)
        config_dict.setdefault("chat_extract_budget_chars", s.CHAT_EXTRACT_BUDGET_CHARS)
        config_dict.setdefault("chat_summary_target_chars", s.CHAT_SUMMARY_TARGET_CHARS)
        # What the browser and ``/stream`` accept is what gets read: the same two
        # constants bound the request body and each file (src/settings/chat.py).
        # ``chat_media_max_bytes`` caps images, PDFs and audio; spreadsheets keep
        # the facade's own ``chat_file_max_bytes`` (their text is parsed here).
        config_dict.setdefault("chat_max_files_per_turn", CHAT_MAX_FILES_PER_TURN)
        config_dict.setdefault("chat_media_max_bytes", CHAT_MAX_FILE_BYTES)
        config_dict.setdefault("redis_url", s.REDIS_URL or None)

        # Logfire observability: dedicated env vars so secrets managers can
        # inject the token separately from the JSON blob; JSON keys win.
        # The defaults (incl. this process's service name) come from
        # src.telemetry so the fingerprint matches what the process-level
        # bootstrap already applied and this configure() is a no-op for Logfire.
        for key, value in logfire_defaults(s).items():
            config_dict.setdefault(key, value)
        # The access log's ``path`` is already credential-redacted
        # (``logging_middleware._SECRET_PATH_SEGMENTS``) and carries no query
        # string; without this Logfire's scrubber rewrites every /auth/* and
        # /credentials path to "[Scrubbed due to 'auth']" (ENG-1034). Ignored by
        # a fleetmule-agents release that predates the field.
        config_dict.setdefault("logfire_unscrubbed_attributes", ("path",))

        # Coerce empty-string optional secrets to None so pydantic sees an
        # absent secret rather than a truthy empty string at read time.
        for k in (
            "openai_api_key",
            "anthropic_api_key",
            "deepseek_api_key",
            "telegram_bot_token",
            "logfire_token",
        ):
            if not config_dict.get(k):
                config_dict[k] = None

        # Fail-fast: google_api_key is required.
        if not config_dict.get("google_api_key"):
            logger.error(
                "agents_configure_failed",
                reason=(
                    "google_api_key is required when CHAT_ENABLED=True. "
                    "Set it in APP_AGENTS_CONFIG or APP_GOOGLE_API_KEY."
                ),
            )
            return _agents_configured

        configure(AgentsConfig(**config_dict))
        _agents_configured = True
        logger.info(
            "agents_configured",
            chat_enabled=True,
            env=s.ENV,
            orchestrator_legs=config_dict.get("orchestrator_models"),
            domain_legs=config_dict.get("domain_models"),
        )
    except Exception:
        logger.error("agents_configure_failed", exc_info=True)

    return _agents_configured
