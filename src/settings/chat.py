from __future__ import annotations

from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class ChatSettings(BaseSettings):
    """Settings for the web chat / AI assistant feature.

    Agent/model configuration (model chains, thinking budgets, API keys) is
    consolidated into a single JSON env var ``APP_AGENTS_CONFIG``.  Fields on
    this class that are NOT inside the JSON blob are UI/API-level concerns
    (feature flag, allowed models, history limits, retry policy).
    """

    # ── Feature flag ─────────────────────────────────────────────────────
    CHAT_ENABLED: bool = False

    # ── Molly Autopilot (inbound-message triage) ─────────────────────────
    # Platform master switch, separate from the per-carrier ``enabled`` and
    # ``claim_autopilot_enabled`` columns. Those two govern what Molly is
    # allowed to *do*; this one governs whether she reads at all.
    #
    # Needed because reading is not free. Classification is a Gemini call and a
    # metered ``uc_autopilot_triage`` usage row per inbound message, on every
    # carrier, from the moment the code deploys — while the per-carrier
    # switches only gate the actions further downstream. Without this flag a
    # deploy silently bills every carrier for a feature none of them enabled.
    #
    # Defaults False so it fails closed: an environment that never sets
    # ``APP_AUTOPILOT_ENABLED`` runs no classification and spends nothing.
    # Turning it on means adding the var to the ECS task's env — the Pydantic
    # default is what runs otherwise.
    AUTOPILOT_ENABLED: bool = False

    # ── UI model picker ──────────────────────────────────────────────────
    CHAT_ALLOWED_MODELS: list[str] = Field(
        default=[
            "anthropic:claude-opus-4-5",
            "anthropic:claude-sonnet-4-5",
            "anthropic:claude-haiku-4-5",
            "google-gla:gemini-2.5-pro",
            "google-gla:gemini-2.5-flash",
            "openai:gpt-5",
            "openai:o3",
            "openai:o4-mini",
        ]
    )
    CHAT_DEFAULT_MODEL: str = "anthropic:claude-sonnet-4-5"

    # ── History limits ───────────────────────────────────────────────────
    CHAT_MAX_HISTORY_MESSAGES: int = 20
    CHAT_MAX_HISTORY_TOKENS: int = 16000

    # ── File-attachment extraction budgets ────────────────────────────────
    # Extracted-text size at which the pipeline hands off to the summarizer
    # instead of passing the full text through to the model. ~10K tokens by
    # default — small/medium files keep full fidelity, only truly large
    # ones get compressed.
    CHAT_EXTRACT_BUDGET_CHARS: int = Field(default=40000, ge=1000, le=1_000_000)
    # Soft ceiling the summarizer aims for on the compressed output.
    CHAT_SUMMARY_TARGET_CHARS: int = Field(default=4000, ge=500, le=50_000)

    # ── Retry policy for Molly web chat ────────────────────────────────
    # The fallback chain itself is sourced from AgentsConfig.orchestrator_models
    # (APP_AGENTS_CONFIG). Each leg is attempted up to CHAT_PER_MODEL_RETRIES
    # times (with exponential backoff) before the chain moves to the next leg.
    CHAT_PER_MODEL_RETRIES: int = Field(default=3, ge=1, le=10)
    CHAT_RETRY_BACKOFF_MS: float = Field(default=200.0, ge=0.0, le=5000.0)

    # ── Cron agent (Molly orchestrator run headlessly on a schedule) ─────
    # Smart top-level model tried first for cron_agent automation runs, before
    # falling back to the normal orchestrator chain (build_chat_model_chain()).
    # Unattended reports benefit from the strongest available reasoning model
    # since there's no user to ask a follow-up if it under-delivers.
    CRON_AGENT_MODEL: str = "google-gla:gemini-3.1-pro-preview"

    # ── LLM provider API keys ────────────────────────────────────────────
    # Kept as individual fields so secrets managers can inject them as
    # separate env vars.  Also accepted inside AGENTS_CONFIG JSON.
    GOOGLE_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    OPENAI_API_KEY: SecretStr | None = None
    DEEPSEEK_API_KEY: SecretStr | None = None

    # ── Observability (Pydantic Logfire) ─────────────────────────────────
    # LOGFIRE_ENABLED turns on pydantic-ai tracing in fleetmule-agents for
    # both the API process and Celery workers.  LOGFIRE_TOKEN ships spans to
    # Logfire cloud; enabled without a token exports via the OTel SDK's
    # OTEL_EXPORTER_OTLP_ENDPOINT instead.  LOGFIRE_INCLUDE_CONTENT=false
    # strips prompts / completions / tool args from spans (PII redaction).
    # Also accepted inside AGENTS_CONFIG JSON (JSON keys take precedence).
    LOGFIRE_ENABLED: bool = False
    LOGFIRE_TOKEN: SecretStr | None = None
    LOGFIRE_INCLUDE_CONTENT: bool = True

    # ── Consolidated agent/model configuration ───────────────────────────
    # Single JSON env var for all agent/model settings.  Fields map 1:1
    # to ``fleetmule_agents.AgentsConfig``.  Example:
    #
    #   APP_AGENTS_CONFIG='{"orchestrator_models":["openai:gpt-5"],...}'
    #
    # When set, the individual API key fields above are merged as fallbacks
    # (JSON keys take precedence).  Computed fields (dev_mode, api_base_url,
    # redis_url) are auto-filled from other settings when not present in
    # the JSON.
    AGENTS_CONFIG: dict[str, Any] | None = None
