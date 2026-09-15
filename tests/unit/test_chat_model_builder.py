"""Unit tests for _build_pydantic_model and CHAT_ALLOWED_MODELS (TKT-036).

Regression coverage for:
  Bug A — _build_pydantic_model constructs the correct provider Model class
           and the result is passed as model= to iter() rather than mutating
           shared AgentsConfig state.
  Bug B — CHAT_ALLOWED_MODELS default contains 8 entries (3 Anthropic +
           2 Google + 3 OpenAI). gemini-2.0-flash was removed from the
           selectable list per product decision; the underlying spec still
           resolves through pydantic-ai's factory if explicitly requested.
"""

from __future__ import annotations

import pytest
from fleetmule_agents import AgentsConfig, configure
from fleetmule_agents.core.config import _current_config
from fleetmule_agents.core.deadline import DeadlineModel
from fleetmule_agents.core.model_factory import ModelFactoryError, _build_single_model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel

from src.settings.chat import ChatSettings


def _build_pydantic_model(spec: str):
    """Thin compatibility shim: delegates to fleetmule_agents._build_single_model."""
    cfg = _current_config()
    return _build_single_model(cfg, "orchestrator", spec)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _configure_agents():
    """Provide a minimal AgentsConfig so _build_from_spec can find API keys."""
    configure(
        AgentsConfig(
            google_api_key="test-google-key",
            anthropic_api_key="test-anthropic-key",
            openai_api_key="test-openai-key",
            bot_api_key="test-bot-key",
        )
    )


# ---------------------------------------------------------------------------
# Bug A — _build_pydantic_model returns correct provider class
# ---------------------------------------------------------------------------


def _provider_model(spec: str):
    """The provider leg inside what ``_build_pydantic_model`` returns.

    Every leg is wrapped in ``DeadlineModel`` — a ``WrapperModel`` that caps the
    whole request on a wall clock — so the provider class is one ``.wrapped``
    down. Asserted here as well as unwrapped, because losing the wrapper would
    silently remove the only bound on a hung provider call.
    """
    model = _build_pydantic_model(spec)
    assert isinstance(model, DeadlineModel), f"{spec} came back unwrapped: {model!r}"
    return model.wrapped


class TestBuildPydanticModel:
    """_build_pydantic_model dispatches to the right pydantic-ai Model class."""

    def test_google_spec_returns_google_model(self):
        """google-gla:gemini-2.5-flash must produce a GoogleModel instance."""
        assert isinstance(_provider_model("google-gla:gemini-2.5-flash"), GoogleModel)

    def test_anthropic_spec_returns_anthropic_model(self):
        """anthropic:claude-sonnet-4-5 must produce an AnthropicModel instance."""
        assert isinstance(
            _provider_model("anthropic:claude-sonnet-4-5"), AnthropicModel
        )

    def test_openai_spec_returns_openai_model(self):
        """openai:gpt-5 must produce an OpenAIChatModel instance."""
        assert isinstance(_provider_model("openai:gpt-5"), OpenAIChatModel)

    def test_openai_o3_returns_openai_model(self):
        """openai:o3 is a newly-added spec and must resolve."""
        assert isinstance(_provider_model("openai:o3"), OpenAIChatModel)

    def test_openai_o4_mini_returns_openai_model(self):
        """openai:o4-mini is a newly-added spec and must resolve."""
        assert isinstance(_provider_model("openai:o4-mini"), OpenAIChatModel)

    def test_invalid_spec_raises_value_error(self):
        """A spec without 'provider:' prefix must raise ValueError."""
        with pytest.raises(ValueError, match="Invalid model spec"):
            _build_pydantic_model("not-a-valid-spec")

    def test_unknown_provider_raises_value_error(self):
        """An unknown provider prefix must raise ValueError."""
        with pytest.raises(ValueError, match="unknown provider"):
            _build_pydantic_model("cohere:command-r")

    def test_missing_openai_key_raises_model_factory_error(self):
        """When openai_api_key is None, requesting an OpenAI model raises."""
        # ModelFactoryError is already imported at module level

        configure(
            AgentsConfig(
                google_api_key="test-google-key",
                anthropic_api_key="test-anthropic-key",
                openai_api_key=None,  # deliberately missing
                bot_api_key="test-bot-key",
            )
        )
        with pytest.raises(ModelFactoryError, match="openai_api_key"):
            _build_pydantic_model("openai:gpt-5")


# ---------------------------------------------------------------------------
# Bug B — CHAT_ALLOWED_MODELS default has 8 entries
# (3 Anthropic + 2 Google + 3 OpenAI; gemini-2.0-flash de-listed)
# ---------------------------------------------------------------------------


class TestChatAllowedModelsDefault:
    """CHAT_ALLOWED_MODELS default list covers all three providers."""

    def test_default_has_eight_entries(self):
        """The default allowed list must have exactly 8 model specs."""
        settings = ChatSettings()
        assert len(settings.CHAT_ALLOWED_MODELS) == 8

    def test_default_covers_three_anthropic_models(self):
        """Three Anthropic models must be present in the default list."""
        settings = ChatSettings()
        anthropic = [
            s for s in settings.CHAT_ALLOWED_MODELS if s.startswith("anthropic:")
        ]
        assert len(anthropic) == 3

    def test_default_covers_two_google_models(self):
        """Two Google models must be present (gemini-2.0-flash de-listed)."""
        settings = ChatSettings()
        google = [
            s for s in settings.CHAT_ALLOWED_MODELS if s.startswith("google-gla:")
        ]
        assert len(google) == 2

    def test_gemini_2_0_flash_removed_from_allowed(self):
        """gemini-2.0-flash must NOT appear in the selectable allowlist."""
        settings = ChatSettings()
        assert "google-gla:gemini-2.0-flash" not in settings.CHAT_ALLOWED_MODELS

    def test_default_covers_three_openai_models(self):
        """Three OpenAI models must be present in the default list."""
        settings = ChatSettings()
        openai = [s for s in settings.CHAT_ALLOWED_MODELS if s.startswith("openai:")]
        assert len(openai) == 3

    def test_all_default_specs_are_in_registry(self):
        """Every default spec must be present in the models registry."""
        from fleetmule_core.services.chat.models_registry import REGISTRY

        settings = ChatSettings()
        for spec in settings.CHAT_ALLOWED_MODELS:
            assert spec in REGISTRY, f"Spec {spec!r} missing from REGISTRY"
