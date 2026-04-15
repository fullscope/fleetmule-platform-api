"""Unit tests for model_chain — chat fallback chain builder.

All tests are async (asyncio_mode = "auto" in pyproject.toml).
_build_single_model and _current_config are patched so no real provider
SDKs are initialised.  get_settings() is patched to supply isolated fake
settings.  reset_chat_model_chain() is called in setup/teardown of every
test to prevent lru_cache cross-test contamination.

NOTE: Tests are commented out until the fleetmule_agents package is available.
"""

# from __future__ import annotations
#
# from collections.abc import AsyncIterator
# from contextlib import asynccontextmanager
# from dataclasses import dataclass
# from unittest.mock import MagicMock, patch
#
# import pytest
# from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
# from pydantic_ai.models.fallback import FallbackModel
# from pydantic_ai.settings import ModelSettings
#
# from src.services.chat.model_chain import (
#     build_chat_model_chain,
#     get_chat_model_chain,
#     reset_chat_model_chain,
# )
# from src.services.chat.retrying_model import RetryingModel
#
# # ---------------------------------------------------------------------------
# # Stub helpers
# # ---------------------------------------------------------------------------
#
#
# @dataclass
# class _StubModel(Model):
#     """Minimal Model implementation used as a fake provider model."""
#
#     _name: str = "stub-provider:stub-model"
#
#     @property
#     def model_name(self) -> str:
#         return self._name
#
#     @property
#     def system(self) -> str:
#         return "stub"
#
#     async def request(self, messages, model_settings, model_request_parameters):
#         raise NotImplementedError  # pragma: no cover
#
#     @asynccontextmanager
#     async def request_stream(
#         self,
#         messages,
#         model_settings,
#         model_request_parameters,
#         run_context=None,
#     ) -> AsyncIterator[StreamedResponse]:
#         yield None  # type: ignore[misc]  # pragma: no cover
#
#
# def _make_fake_settings(
#     chain: list[str],
#     retries: int = 3,
#     backoff_ms: float = 200.0,
# ) -> MagicMock:
#     """Return a MagicMock that mimics the three chain-related settings fields."""
#     s = MagicMock()
#     s.CHAT_FALLBACK_CHAIN = chain
#     s.CHAT_PER_MODEL_RETRIES = retries
#     s.CHAT_RETRY_BACKOFF_MS = backoff_ms
#     return s
#
#
# _THREE_SPECS = ["provider:model-a", "provider:model-b", "provider:model-c"]
#
# # ---------------------------------------------------------------------------
# # Fixtures
# # ---------------------------------------------------------------------------
#
#
# @pytest.fixture(autouse=True)
# def _clear_cache():
#     """Ensure every test starts and ends with a clean lru_cache."""
#     reset_chat_model_chain()
#     yield
#     reset_chat_model_chain()
#
#
# # Patch targets — both symbols are imported inside build_chat_model_chain()
# _PATCH_BUILD = "fleetmule_agents.core.model_factory._build_single_model"
# _PATCH_CFG = "fleetmule_agents.core.config._current_config"
# _PATCH_SETTINGS = "src.services.chat.model_chain.get_settings"
# _PATCH_LOGGER = "src.services.chat.model_chain.logger"
#
# # ---------------------------------------------------------------------------
# # Tests
# # ---------------------------------------------------------------------------
#
#
# class TestGetChatModelChainCaching:
#     """get_chat_model_chain() is memoised; reset_chat_model_chain() clears it."""
#
#     def test_get_chat_model_chain_is_cached(self):
#         """Same object returned on repeated calls; fresh object after reset."""
#         stub = _StubModel()
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, return_value=stub),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER),
#         ):
#             first = get_chat_model_chain()
#             second = get_chat_model_chain()
#             assert first is second
#
#             reset_chat_model_chain()
#             third = get_chat_model_chain()
#             # After reset, the cache is cleared so a new FallbackModel is built
#             assert third is not first
#
#     def test_reset_chat_model_chain_clears_cache(self):
#         """build_chat_model_chain is called twice when reset between calls."""
#         stub = _StubModel()
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, return_value=stub),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER),
#             patch(
#                 "src.services.chat.model_chain.build_chat_model_chain",
#                 wraps=build_chat_model_chain,
#             ) as mock_builder,
#         ):
#             get_chat_model_chain()
#             reset_chat_model_chain()
#             get_chat_model_chain()
#
#         assert mock_builder.call_count == 2
#
#
# class TestBuildChatModelChainHappyPath:
#     """build_chat_model_chain() with all legs building successfully."""
#
#     def test_returns_fallback_model_with_retrying_legs(self):
#         """FallbackModel is returned with one RetryingModel per spec."""
#         stub = _StubModel()
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, return_value=stub),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER),
#         ):
#             chain = build_chat_model_chain()
#
#         assert isinstance(chain, FallbackModel)
#         # FallbackModel stores legs in .models
#         assert len(chain.models) == len(_THREE_SPECS)
#         for leg in chain.models:
#             assert isinstance(leg, RetryingModel)
#
#     def test_chat_chain_built_log_emitted(self):
#         """chat_chain_built info log is emitted once on success."""
#         stub = _StubModel()
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, return_value=stub),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER) as mock_log,
#         ):
#             build_chat_model_chain()
#
#         mock_log.info.assert_called_once()
#         assert mock_log.info.call_args.args[0] == "chat_chain_built"
#
#
# class TestBuildChatModelChainSkippedLeg:
#     """build_chat_model_chain() skips broken legs and logs a warning."""
#
#     def test_skips_broken_leg_and_continues(self):
#         """One failing spec is skipped; remaining legs form the chain."""
#         good_stub = _StubModel()
#
#         # Only model-b fails to build
#         def _build_side_effect(cfg, profile, spec):
#             if spec == "provider:model-b":
#                 raise RuntimeError("missing API key")
#             return good_stub
#
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, side_effect=_build_side_effect),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER) as mock_log,
#         ):
#             chain = build_chat_model_chain()
#
#         # Two legs survive
#         assert isinstance(chain, FallbackModel)
#         assert len(chain.models) == 2
#
#         # chat_chain_leg_skipped warning logged for the broken spec
#         warning_events = [c.args[0] for c in mock_log.warning.call_args_list]
#         assert "chat_chain_leg_skipped" in warning_events
#
#     def test_all_legs_broken_raises_runtime_error(self):
#         """RuntimeError raised when zero legs survive."""
#         fake_settings = _make_fake_settings(_THREE_SPECS)
#
#         with (
#             patch(_PATCH_BUILD, side_effect=RuntimeError("bad")),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER),
#         ):
#             with pytest.raises(RuntimeError, match="chat fallback chain is empty"):
#                 build_chat_model_chain()
#
#
# class TestBuildChatModelChainSettings:
#     """build_chat_model_chain() propagates settings to each RetryingModel leg."""
#
#     def test_retrying_model_respects_max_attempts_and_backoff(self):
#         """max_attempts and backoff_ms on each leg match settings values."""
#         stub = _StubModel()
#         custom_retries = 5
#         custom_backoff = 333.0
#         fake_settings = _make_fake_settings(
#             ["spec:a", "spec:b"],
#             retries=custom_retries,
#             backoff_ms=custom_backoff,
#         )
#
#         with (
#             patch(_PATCH_BUILD, return_value=stub),
#             patch(_PATCH_CFG, return_value=MagicMock()),
#             patch(_PATCH_SETTINGS, return_value=fake_settings),
#             patch(_PATCH_LOGGER),
#         ):
#             chain = build_chat_model_chain()
#
#         for leg in chain.models:
#             assert isinstance(leg, RetryingModel)
#             assert leg.max_attempts == custom_retries
#             assert leg.backoff_ms == custom_backoff
