from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings

# ── Orchestrator chain default ────────────────────────────────────────────────
# Flagship reasoning models first (GPT-5 / Claude Opus 4.6 / Gemini 2.5 Pro),
# then balanced fallbacks (Claude Sonnet 4.6 / Gemini 2.5 Flash / GPT-5-mini).
# This default is intentionally shared by CHAT_ORCHESTRATOR_CHAIN and
# CHAT_FALLBACK_CHAIN so the Molly web-chat path and the agent orchestrator
# converge on the same model ordering by default; operators can override each
# setting independently.
_ORCHESTRATOR_CHAIN_DEFAULT: list[str] = [
    "openai:gpt-5",  # leg 1 — flagship reasoning, OpenAI
    "anthropic:claude-opus-4-6",  # leg 2 — flagship reasoning, Anthropic
    "google-gla:gemini-2.5-pro",  # leg 3 — flagship reasoning, Google
    "anthropic:claude-sonnet-4-6",  # leg 4 — balanced fallback, Anthropic
    "google-gla:gemini-2.5-flash",  # leg 5 — balanced fallback, Google
]


class ChatSettings(BaseSettings):
    """Settings for the web chat / AI assistant feature."""

    # Feature flag — set to True to enable the /api/v1/clients/{id}/chat/* routes
    CHAT_ENABLED: bool = False

    # Models users can choose from in the UI. JSON list, e.g.:
    #   APP_CHAT_ALLOWED_MODELS='["anthropic:claude-sonnet-4-5","google-gla:gemini-2.5-flash"]'
    CHAT_ALLOWED_MODELS: list[str] = Field(
        default=[
            # Anthropic
            "anthropic:claude-opus-4-5",
            "anthropic:claude-sonnet-4-5",
            "anthropic:claude-haiku-4-5",
            # Google
            "google-gla:gemini-2.5-pro",
            "google-gla:gemini-2.5-flash",
            # OpenAI
            "openai:gpt-5",
            "openai:o3",
            "openai:o4-mini",
        ]
    )

    # ── DEPRECATED per-profile primary/fallback pairs ─────────────────────
    # These 2-leg settings were used by the _leg_list() helper in main.py
    # prior to ticket 49.  They are retained for back-compat / rollback but
    # are no longer read by _configure_agents().  Use CHAT_*_CHAIN instead.

    #: Deprecated — use CHAT_ORCHESTRATOR_CHAIN.
    CHAT_DEFAULT_MODEL: str = "anthropic:claude-sonnet-4-5"
    #: Deprecated — use CHAT_ORCHESTRATOR_CHAIN.
    CHAT_ORCHESTRATOR_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    #: Deprecated — use CHAT_DOMAIN_CHAIN.
    CHAT_DOMAIN_MODEL: str = "anthropic:claude-sonnet-4-5"
    #: Deprecated — use CHAT_DOMAIN_CHAIN.
    CHAT_DOMAIN_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    #: Deprecated — use CHAT_ENFORCE_CHAIN.
    CHAT_ENFORCE_MODEL: str = "anthropic:claude-haiku-4-5"
    #: Deprecated — use CHAT_ENFORCE_CHAIN.
    CHAT_ENFORCE_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    #: Deprecated — use CHAT_VISION_CHAIN.
    CHAT_VISION_MODEL: str = "google-gla:gemini-2.5-flash"
    #: Deprecated — use CHAT_AUDIO_CHAIN.
    CHAT_AUDIO_MODEL: str = "google-gla:gemini-2.5-flash"

    # ── Per-profile N-leg fallback chains (ticket 49) ─────────────────────
    # Each list is fed directly into AgentsConfig.*_models at startup.
    # fleetmule_agents.core.model_factory.build_model() wraps the list in a
    # FallbackModel(*legs) at build time, so legs are tried in order.
    # Override via APP_CHAT_*_CHAIN as a JSON array, e.g.:
    #   APP_CHAT_ORCHESTRATOR_CHAIN='["openai:gpt-5","anthropic:claude-opus-4-6"]'

    CHAT_ORCHESTRATOR_CHAIN: list[str] = Field(
        default=_ORCHESTRATOR_CHAIN_DEFAULT,
        description=(
            "Ordered fallback chain for the orchestrator profile. "
            "Legs are tried in order; fleetmule_agents wraps the list in a "
            "FallbackModel at build time. Flagship reasoning models first, "
            "balanced fallbacks at tail. "
            "Override via APP_CHAT_ORCHESTRATOR_CHAIN as a JSON list."
        ),
    )
    CHAT_DOMAIN_CHAIN: list[str] = Field(
        default=[
            "anthropic:claude-sonnet-4-6",  # leg 1 — balanced, Anthropic
            "google-gla:gemini-2.5-flash",  # leg 2 — balanced, Google
            "openai:gpt-5",  # leg 3 — OpenAI cross-provider guard
            "google-gla:gemini-2.5-pro",  # leg 4 — heavy fallback, Google
        ],
        description=(
            "Ordered fallback chain for the domain profile (structured / "
            "schema reasoning). Balanced models first with cross-provider "
            "diversity. Override via APP_CHAT_DOMAIN_CHAIN as a JSON list."
        ),
    )
    CHAT_ENFORCE_CHAIN: list[str] = Field(
        default=[
            "anthropic:claude-haiku-4-5",  # leg 1 — cheap+fast, Anthropic
            "google-gla:gemini-2.5-flash-lite",  # leg 2 — cheap+fast, Google
            "openai:o4-mini",  # leg 3 — cheap reasoning, OpenAI
            "google-gla:gemini-2.5-flash",  # leg 4 — standard fallback, Google
        ],
        description=(
            "Ordered fallback chain for the enforce profile (lightweight "
            "validation / classification). Cheap-and-fast first. "
            "Override via APP_CHAT_ENFORCE_CHAIN as a JSON list."
        ),
    )
    CHAT_VISION_CHAIN: list[str] = Field(
        default=[
            "google-gla:gemini-2.5-flash",  # leg 1 — multimodal, Google
            "anthropic:claude-sonnet-4-6",  # leg 2 — multimodal, Anthropic
            "openai:gpt-4o",  # leg 3 — multimodal, OpenAI
        ],
        description=(
            "Ordered fallback chain for the vision profile (OCR / image "
            "understanding). Only multimodal-capable providers. "
            "Override via APP_CHAT_VISION_CHAIN as a JSON list."
        ),
    )
    CHAT_AUDIO_CHAIN: list[str] = Field(
        default=[
            "google-gla:gemini-2.5-flash",  # leg 1 — native audio, Google
            "openai:gpt-4o-audio-preview",  # leg 2 — native audio, OpenAI
        ],
        description=(
            "Ordered fallback chain for the audio profile (transcription / "
            "audio understanding). Anthropic is excluded — no native audio "
            "input as of 2026-04. "
            "Override via APP_CHAT_AUDIO_CHAIN as a JSON list."
        ),
    )

    # ── Thinking budgets ──────────────────────────────────────────────────
    CHAT_GEMINI_THINKING_BUDGET: int = 16384
    CHAT_ANTHROPIC_THINKING_BUDGET: int = 0

    # ── History limits ────────────────────────────────────────────────────
    CHAT_MAX_HISTORY_MESSAGES: int = 20
    CHAT_MAX_HISTORY_TOKENS: int = 16000

    # ── MCP connectivity ──────────────────────────────────────────────────
    CHAT_MCP_SERVER_URL: str = "http://localhost:8000/mcp-9f7b2c4e1a3d/"

    # ── Fallback chain for Molly web chat (ticket 48) ────────────────────────
    # Ordered list of model specs tried for every Molly chat request.
    # Each spec is attempted up to CHAT_PER_MODEL_RETRIES times (with
    # exponential back-off) before the chain moves to the next leg.
    # Default matches CHAT_ORCHESTRATOR_CHAIN so both paths use the same
    # model ordering out of the box (ticket 49). Kept as a separate setting
    # so operators can override each independently.
    # Override via APP_CHAT_FALLBACK_CHAIN as a JSON list, e.g.:
    #   APP_CHAT_FALLBACK_CHAIN='["openai:gpt-5","anthropic:claude-opus-4-6"]'
    CHAT_FALLBACK_CHAIN: list[str] = Field(
        default=_ORCHESTRATOR_CHAIN_DEFAULT,
        description=(
            "Ordered fallback chain for the Molly web chat. Each spec is "
            "tried up to CHAT_PER_MODEL_RETRIES times (with exponential "
            "backoff) before falling through to the next leg. Default matches "
            "CHAT_ORCHESTRATOR_CHAIN. Override via APP_CHAT_FALLBACK_CHAIN as "
            "a JSON list."
        ),
    )
    CHAT_PER_MODEL_RETRIES: int = Field(default=3, ge=1, le=10)
    CHAT_RETRY_BACKOFF_MS: float = Field(default=200.0, ge=0.0, le=5000.0)

    # ── LLM provider API keys ──────────────────────────────────────────
    GOOGLE_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    DEEPSEEK_API_KEY: str | None = None
