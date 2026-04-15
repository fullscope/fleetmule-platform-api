"""model_chain — build and cache the Molly web-chat fallback chain.

Public API
----------
``build_chat_model_chain()``
    Build a fresh ``FallbackModel`` whose legs are ``RetryingModel``-wrapped
    single-provider models sourced from ``CHAT_FALLBACK_CHAIN``.  Called once
    at first access via the memoised accessor below.

``get_chat_model_chain()``
    Memoised (``lru_cache(maxsize=1)``) accessor.  Returns the same
    ``FallbackModel`` for the lifetime of the process; call
    ``reset_chat_model_chain()`` in tests to clear the cache.

``reset_chat_model_chain()``
    Clear the ``lru_cache`` so the next call to ``get_chat_model_chain()``
    rebuilds the chain.  Useful in tests and after dynamic reconfiguration.

Design notes
------------
* All imports from ``fleetmule_agents`` internals are **centralised here**.
  ``chat_service.py`` must not import ``_build_single_model`` directly.
* Chain construction is intentionally lazy (triggered on first
  ``get_chat_model_chain()`` call, not at import time) so that importing this
  module in tests never triggers provider-SDK initialisation.
* Individual leg failures (missing API key, malformed spec) are logged and
  skipped; the chain raises only if *all* legs fail.
* The ``FallbackModel`` ``fallback_on`` tuple covers both exception-level and
  wrapped-provider-level errors.  Low-level network errors are handled at the
  ``RetryingModel`` layer before they reach ``FallbackModel``.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache

import httpx
import structlog
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.models.fallback import FallbackModel

from src.services.chat.retrying_model import RetryingModel
from src.settings import get_settings

logger = structlog.get_logger(__name__)


def build_chat_model_chain() -> FallbackModel:
    """Build a ``FallbackModel`` from ``CHAT_FALLBACK_CHAIN`` settings.

    Each spec in ``CHAT_FALLBACK_CHAIN`` is built via
    ``fleetmule_agents.core.model_factory._build_single_model`` (orchestrator
    profile) and wrapped in a ``RetryingModel``.  Specs that fail to build are
    skipped with a ``chat_chain_leg_skipped`` log line.

    Returns:
        A ``FallbackModel`` containing at least one ``RetryingModel`` leg.

    Raises:
        RuntimeError: All specs in ``CHAT_FALLBACK_CHAIN`` failed to build.
    """
    # All imports of fleetmule_agents internals live here — nowhere else.
    # from fleetmule_agents.core.config import _current_config  # noqa: PLC0415
    # from fleetmule_agents.core.model_factory import _build_single_model  # noqa: PLC0415
    try:
        from fleetmule_agents.core.config import _current_config  # noqa: PLC0415
        from fleetmule_agents.core.model_factory import (
            _build_single_model,  # noqa: PLC0415
        )
    except ImportError as err:
        raise RuntimeError(
            "fleetmule_agents is not installed — chat fallback chain cannot be built"
        ) from err

    settings = get_settings()
    cfg = _current_config()

    legs: list[RetryingModel] = []
    built_specs: list[str] = []

    for spec in settings.CHAT_FALLBACK_CHAIN:
        try:
            bare_model = _build_single_model(cfg, "orchestrator", spec)
            legs.append(
                RetryingModel(
                    bare_model,
                    max_attempts=settings.CHAT_PER_MODEL_RETRIES,
                    backoff_ms=settings.CHAT_RETRY_BACKOFF_MS,
                )
            )
            built_specs.append(spec)
        except Exception as exc:
            logger.warning(
                "chat_chain_leg_skipped",
                model_spec=spec,
                error=str(exc),
                exc_info=True,
            )

    if not legs:
        raise RuntimeError(
            "chat fallback chain is empty — check CHAT_FALLBACK_CHAIN and "
            "provider API keys"
        )

    total_max_attempts = len(legs) * settings.CHAT_PER_MODEL_RETRIES
    logger.info(
        "chat_chain_built",
        legs=built_specs,
        per_leg_attempts=settings.CHAT_PER_MODEL_RETRIES,
        total_max_attempts=total_max_attempts,
    )

    # FallbackModel fallback_on: the RetryingModel exhausts per-leg retries
    # and re-raises; FallbackModel then catches these and moves to the next
    # leg.  This tuple MUST stay in sync with RetryingModel._RETRYABLE —
    # anything the inner wrapper retries is also a fall-through signal for
    # the outer FallbackModel.  If a raw httpx/asyncio error is missing from
    # this tuple, FallbackModel._should_fallback() returns False for it and
    # the exception propagates immediately, skipping every subsequent leg —
    # defeating the cascade (see ticket 48 backend-code-reviewer finding #1).
    return FallbackModel(
        legs[0],
        *legs[1:],
        fallback_on=(
            ModelAPIError,
            UnexpectedModelBehavior,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ),
    )


@lru_cache(maxsize=1)
def get_chat_model_chain() -> FallbackModel:
    """Return the process-scoped ``FallbackModel`` for Molly web chat.

    Built once on first call; subsequent calls return the cached instance.
    """
    return build_chat_model_chain()


def reset_chat_model_chain() -> None:
    """Clear the ``lru_cache`` so the next call rebuilds the chain.

    Useful in tests and after dynamic reconfiguration.
    """
    get_chat_model_chain.cache_clear()
