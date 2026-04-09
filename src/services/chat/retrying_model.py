"""RetryingModel — per-leg retry wrapper for the Molly chat fallback chain.

Subclasses ``pydantic_ai.models.wrapper.WrapperModel`` and overrides
``request()`` and ``request_stream()`` to retry on transient errors before
the ``FallbackModel`` outer loop moves to the next leg.

Retry semantics
---------------
* Up to ``max_attempts`` total attempts (1 = no retries).
* Exponential back-off: ``backoff_ms * 2^attempt`` milliseconds between
  attempts (attempt index starts at 0, so the *first* sleep is
  ``backoff_ms * 1 = backoff_ms``).
* Only exceptions in ``_RETRYABLE`` propagate the retry loop; anything else
  is re-raised immediately so the ``FallbackModel`` can decide whether to
  fall through.
* For ``request_stream()``, the retry logic applies **only** to the initial
  context-manager acquisition.  Once the stream is yielded to the consumer,
  mid-stream errors propagate unchanged — the consumer already has partial
  tokens and retrying would produce duplicate content.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import structlog
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import (
    KnownModelName,
    Model,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

logger = structlog.get_logger(__name__)

# Exhaustive set of retryable exception types.  Anything outside this tuple
# propagates immediately so the FallbackModel outer loop can decide.
# This tuple MUST stay in sync with the FallbackModel fallback_on tuple in
# model_chain.py — anything we retry here must also be a fall-through
# signal for the outer FallbackModel, otherwise raw httpx/asyncio errors
# would exhaust retries and then skip the rest of the chain.
_RETRYABLE: tuple[type[Exception], ...] = (
    ModelAPIError,  # covers ModelHTTPError subclass
    UnexpectedModelBehavior,
    asyncio.TimeoutError,
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)


@dataclass(init=False)
class RetryingModel(WrapperModel):
    """A ``WrapperModel`` that retries the wrapped model up to ``max_attempts`` times.

    Designed to be used as a leg inside ``FallbackModel``:

    .. code-block:: python

        FallbackModel(
            RetryingModel(model_a, max_attempts=3),
            RetryingModel(model_b, max_attempts=3),
        )

    Args:
        wrapped:       Inner ``Model`` instance (or ``KnownModelName`` string).
        max_attempts:  Total number of attempts per call (1 = no retries).
        backoff_ms:    Base back-off delay in milliseconds; doubles each attempt.
    """

    max_attempts: int
    backoff_ms: float

    def __init__(
        self,
        wrapped: Model | KnownModelName | str,
        *,
        max_attempts: int = 3,
        backoff_ms: float = 200.0,
    ) -> None:
        # WrapperModel.__init__ calls infer_model(wrapped) and stores it as
        # self.wrapped.  We must call it explicitly because we're a
        # @dataclass(init=False).
        super().__init__(wrapped)
        self.max_attempts = max_attempts
        self.backoff_ms = backoff_ms

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Forward ``request()`` with per-attempt retry on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                return await self.wrapped.request(
                    messages, model_settings, model_request_parameters
                )
            except _RETRYABLE as exc:
                last_exc = exc
                if attempt < self.max_attempts - 1:
                    logger.warning(
                        "retrying_model_attempt_failed",
                        model_name=self.wrapped.model_name,
                        attempt=attempt + 1,
                        max_attempts=self.max_attempts,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                    )
                    delay_s = self.backoff_ms * (2**attempt) / 1000.0
                    await asyncio.sleep(delay_s)
                else:
                    # Final attempt — log then re-raise so FallbackModel can
                    # catch it (or the exception propagates to the caller).
                    logger.warning(
                        "retrying_model_attempt_failed",
                        model_name=self.wrapped.model_name,
                        attempt=attempt + 1,
                        max_attempts=self.max_attempts,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                    )
                    raise
        # Unreachable — the loop always returns or raises.  Kept for mypy.
        assert last_exc is not None
        raise last_exc  # pragma: no cover

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        """Forward ``request_stream()`` with retry only on stream *acquisition*.

        Once the stream context manager has been successfully entered and
        yielded to the consumer, any mid-stream errors are allowed to
        propagate unchanged — the consumer already has partial tokens and
        retrying would produce duplicate or incorrect content.

        Implementation detail: the consumer's ``async for chunk in stream``
        runs inside our ``yield`` statement, so mid-stream provider errors
        would also hit our ``except`` block. We use a ``yielded`` flag to
        distinguish pre-yield (acquisition) failures (retryable) from
        post-yield (mid-stream) failures (always re-raise).
        """
        for attempt in range(self.max_attempts):
            yielded = False
            try:
                async with self.wrapped.request_stream(
                    messages,
                    model_settings,
                    model_request_parameters,
                    run_context,
                ) as stream:
                    yielded = True
                    yield stream
                    return
            except _RETRYABLE as exc:
                if yielded:
                    # Mid-stream error — partial tokens are already downstream.
                    # Retrying would produce duplicate/conflicting content, so
                    # propagate unchanged and let the caller handle it.
                    raise
                if attempt < self.max_attempts - 1:
                    logger.warning(
                        "retrying_model_attempt_failed",
                        model_name=self.wrapped.model_name,
                        attempt=attempt + 1,
                        max_attempts=self.max_attempts,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                        phase="stream_acquisition",
                    )
                    delay_s = self.backoff_ms * (2**attempt) / 1000.0
                    await asyncio.sleep(delay_s)
                else:
                    logger.warning(
                        "retrying_model_attempt_failed",
                        model_name=self.wrapped.model_name,
                        attempt=attempt + 1,
                        max_attempts=self.max_attempts,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                        phase="stream_acquisition",
                    )
                    raise
