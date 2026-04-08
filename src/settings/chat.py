from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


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
            "google-gla:gemini-2.0-flash",
            # OpenAI
            "openai:gpt-5",
            "openai:o3",
            "openai:o4-mini",
        ]
    )

    # ── Model spec defaults for the orchestrator ──────────────────────────
    CHAT_DEFAULT_MODEL: str = "anthropic:claude-sonnet-4-5"
    CHAT_ORCHESTRATOR_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    CHAT_DOMAIN_MODEL: str = "anthropic:claude-sonnet-4-5"
    CHAT_DOMAIN_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    CHAT_ENFORCE_MODEL: str = "anthropic:claude-haiku-4-5"
    CHAT_ENFORCE_MODEL_FALLBACK: str | None = "google-gla:gemini-2.5-flash"
    CHAT_VISION_MODEL: str = "google-gla:gemini-2.5-flash"
    CHAT_AUDIO_MODEL: str = "google-gla:gemini-2.5-flash"

    # ── Thinking budgets ──────────────────────────────────────────────────
    CHAT_GEMINI_THINKING_BUDGET: int = 2048
    CHAT_ANTHROPIC_THINKING_BUDGET: int = 0

    # ── History limits ────────────────────────────────────────────────────
    CHAT_MAX_HISTORY_MESSAGES: int = 20
    CHAT_MAX_HISTORY_TOKENS: int = 16000

    # ── MCP connectivity ──────────────────────────────────────────────────
    CHAT_MCP_SERVER_URL: str = "http://localhost:8000/mcp-9f7b2c4e1a3d/"

    # ── API keys (Anthropic + OpenAI — Google already in AgentSettings) ──
    ANTHROPIC_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
