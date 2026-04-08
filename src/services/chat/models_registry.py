"""Static registry mapping model spec strings to display metadata.

Used by GET /api/v1/chat/models to return human-readable model info to the UI.
Unknown spec strings fall back to a synthetic ModelInfo derived from the spec.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    spec: str
    display_name: str
    provider: str
    supports_vision: bool
    supports_thinking: bool


REGISTRY: dict[str, ModelInfo] = {
    "anthropic:claude-sonnet-4-5": ModelInfo(
        "anthropic:claude-sonnet-4-5",
        "Claude Sonnet 4.5",
        "anthropic",
        True,
        True,
    ),
    "anthropic:claude-opus-4-5": ModelInfo(
        "anthropic:claude-opus-4-5",
        "Claude Opus 4.5",
        "anthropic",
        True,
        True,
    ),
    "anthropic:claude-haiku-4-5": ModelInfo(
        "anthropic:claude-haiku-4-5",
        "Claude Haiku 4.5",
        "anthropic",
        True,
        False,
    ),
    "google-gla:gemini-2.5-flash": ModelInfo(
        "google-gla:gemini-2.5-flash",
        "Gemini 2.5 Flash",
        "google",
        True,
        True,
    ),
    "google-gla:gemini-2.5-pro": ModelInfo(
        "google-gla:gemini-2.5-pro",
        "Gemini 2.5 Pro",
        "google",
        True,
        True,
    ),
    "google-gla:gemini-2.0-flash": ModelInfo(
        "google-gla:gemini-2.0-flash",
        "Gemini 2.0 Flash",
        "google",
        True,
        False,
    ),
    "openai:gpt-5": ModelInfo(
        "openai:gpt-5",
        "GPT-5",
        "openai",
        True,
        False,
    ),
    "openai:gpt-5-mini": ModelInfo(
        "openai:gpt-5-mini",
        "GPT-5 mini",
        "openai",
        True,
        False,
    ),
    "openai:o3": ModelInfo(
        "openai:o3",
        "o3",
        "openai",
        True,
        True,
    ),
    "openai:o4-mini": ModelInfo(
        "openai:o4-mini",
        "o4-mini",
        "openai",
        True,
        True,
    ),
}


def get_model_info(spec: str) -> ModelInfo:
    """Return known ModelInfo for spec, or a synthetic fallback for unknown specs."""
    if spec in REGISTRY:
        return REGISTRY[spec]
    provider = spec.split(":", 1)[0] if ":" in spec else "unknown"
    return ModelInfo(spec, spec, provider, False, False)
